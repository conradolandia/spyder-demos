#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# %% IMPORTS
import numpy as np
import yfinance as yf
from scipy.optimize import minimize
from typing import Tuple, Dict


# %% DOWNLOAD / LOAD
def generate_synthetic_prices(
    n_assets: int = 5, n_days: int = 1500, seed: int = 42
) -> np.ndarray:
    """
    Generate synthetic price series using geometric Brownian motion.
    """
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.05, 0.15, n_assets)
    sigma = rng.uniform(0.1, 0.3, n_assets)
    dt = 1 / 252
    prices = np.zeros((n_days, n_assets))
    prices[0] = 100

    for t in range(1, n_days):
        shock = rng.normal(0, 1, n_assets)
        prices[t] = prices[t - 1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shock
        )
    return prices


def download_prices(
    symbols: list[str], start: str = "2026-10-01", testing: bool = False
) -> np.ndarray:
    """
    Download prices using yfinance.
    """
    if testing:
        print("Testing mode: using synthetic data")
        return generate_synthetic_prices(len(symbols))
    try:
        data = yf.download(
            tickers=symbols,
            start=start,
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        if data.empty:
            raise RuntimeError("Empty dataset")

        prices = data["Close"]
        prices = prices.dropna()
        if prices.shape[0] < 2:
            raise RuntimeError("Too few observations")
        print(f"Data available. Prices for the selected symbols [{symbols}]:\n{prices.values}")
        return prices.values
    except Exception:
        print("Can't download data!")


# %% RETURNS HELPERS
def compute_log_returns(prices: np.ndarray) -> np.ndarray:
    """
    Compute log returns from price matrix.
    """
    assert prices.shape[0] > 1, "Need at least two observations"
    returns = np.log(prices[1:] / prices[:-1])
    return returns


def annualized_mean(returns: np.ndarray) -> np.ndarray:
    """
    Annualized mean returns.
    """
    return np.mean(returns, axis=0) * 252


def annualized_covariance(returns: np.ndarray) -> np.ndarray:
    """
    Annualized covariance matrix.
    """
    return np.cov(returns, rowvar=False) * 252


# %% MARKOWITZ PORTFOLIO
class MarkowitzPortfolio:
    """
    Mean-variance portfolio analysis from a returns matrix.
    """

    def __init__(self, returns: np.ndarray):
        assert returns.ndim == 2, "Returns must be a 2D array"
        assert returns.shape[0] > 1, "Need at least two observations"
        self.returns = returns
        self.n_assets = returns.shape[1]
        self.mean_ret = annualized_mean(returns)
        self.cov_matrix = annualized_covariance(returns)

    def portfolio_return(self, weights: np.ndarray) -> float:
        return float(np.dot(weights, self.mean_ret))

    def portfolio_variance(self, weights: np.ndarray) -> float:
        return float(np.dot(weights, self.cov_matrix @ weights))

    def portfolio_volatility(self, weights: np.ndarray) -> float:
        return float(np.sqrt(self.portfolio_variance(weights)))

    def portfolio_sharpe(
        self, weights: np.ndarray, risk_free: float = 0
    ) -> float:
        r = self.portfolio_return(weights)
        v = self.portfolio_volatility(weights)
        assert v > 0
        return float((r - risk_free) / v)

    def monte_carlo(
        self, weights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        returns = weights @ self.mean_ret
        var = np.einsum("ij,jk,ik->i", weights, self.cov_matrix, weights)
        vol = np.sqrt(var)
        sharpe = returns / vol
        return returns, vol, sharpe

    def maximize_sharpe(self) -> np.ndarray:
        n = self.n_assets

        def objective(w):
            return -self.portfolio_sharpe(w)

        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bounds = tuple((0, 1) for _ in range(n))
        initial = np.ones(n) / n
        result = minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        assert result.success
        return result.x

    def minimum_variance(self) -> np.ndarray:
        n = self.n_assets

        def objective(w):
            return self.portfolio_variance(w)

        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bounds = tuple((0, 1) for _ in range(n))
        initial = np.ones(n) / n
        result = minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        assert result.success
        return result.x

    def markowitz_constants(self) -> Tuple[float, float, float]:
        inv_cov = np.linalg.inv(self.cov_matrix)
        ones = np.ones(self.n_assets)
        A = ones @ inv_cov @ ones
        B = ones @ inv_cov @ self.mean_ret
        C = self.mean_ret @ inv_cov @ self.mean_ret
        print(f"Markowitz constants: {float(A)}, {float(B)}, {float(C)}")
        return float(A), float(B), float(C)

    def efficient_frontier(
        self, points: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Vectorized analytical efficient frontier.
        """
        A, B, C = self.markowitz_constants()
        r = np.linspace(self.mean_ret.min(), self.mean_ret.max(), points)
        variance = (A * r**2 - 2 * B * r + C) / (A * C - B**2)
        vol = np.sqrt(variance)
        return vol, r


# %% WEIGHT UTILITIES
def random_weights(n_assets: int) -> np.ndarray:
    w = np.random.random(n_assets)
    w /= w.sum()
    return w


def generate_random_portfolios(n_sim: int, n_assets: int) -> np.ndarray:
    weights = np.random.random((n_sim, n_assets))
    weights /= weights.sum(axis=1)[:, None]
    return weights


# %% EXAMPLE PIPELINE
def run_example() -> Dict[str, np.ndarray]:
    symbols = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
    prices = download_prices(symbols, "2025-01-01")
    returns = compute_log_returns(prices)
    portfolio = MarkowitzPortfolio(returns)
    weights = generate_random_portfolios(5000, portfolio.n_assets)
    r, v, s = portfolio.monte_carlo(weights)
    w_sharpe = portfolio.maximize_sharpe()
    w_minvol = portfolio.minimum_variance()
    frontier_vol, frontier_ret = portfolio.efficient_frontier()
    return {
        "montecarlo_returns": r,
        "montecarlo_vol": v,
        "montecarlo_sharpe": s,
        "max_sharpe_weights": w_sharpe,
        "min_vol_weights": w_minvol,
        "frontier_vol": frontier_vol,
        "frontier_ret": frontier_ret,
    }


# %% MAIN
if __name__ == "__main__":
    print("Example run started...")
    results = run_example()
    print(results)
    print("Example run completed!")
