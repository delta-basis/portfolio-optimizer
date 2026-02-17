import matplotlib.pyplot as plt
import numpy as np
from optimizer import PortfolioOptimizer

# User Config

TICKERS = ['AVGO','MU','TSM','NVDA']
START_DATE = '2018-01-01'
END_DATE = '2026-02-15'
RISK_FREE_RATE = 0.01
NUM_PORTFOLIOS = 10000


# Initialize Optimizer

optimizer = PortfolioOptimizer(TICKERS, START_DATE, END_DATE, RISK_FREE_RATE)
results = optimizer.simulate_portfolios(NUM_PORTFOLIOS)
optimal = optimizer.get_optimal_portfolios(results)

# Convert results to arrays for plotting

returns = np.array(results['returns'])
volatility = np.array(results['volatility'])
sharpe = np.array(results['sharpe'])
weights = np.array(results['weights'])


# Plot Efficient Frontier
plt.figure(figsize=(10, 7))

# Plot all simulated portfolios
scatter = plt.scatter(volatility, returns, c=sharpe, cmap='viridis', alpha=0.6, edgecolor='k')
plt.colorbar(scatter, label='Sharpe Ratio')

# Plot individual stocks
stock_returns = optimizer.expected_returns.values
stock_volatility = np.sqrt(np.diag(optimizer.cov_matrix))

for i, ticker in enumerate(TICKERS):
    plt.scatter(stock_volatility[i], stock_returns[i], marker='X', s=200, color='black')
    plt.text(stock_volatility[i], stock_returns[i], ticker, fontsize=10, ha='right', va='bottom')

# Highlight Optimal Portfolios
plt.scatter(optimal['max_sharpe']['volatility'],
            optimal['max_sharpe']['returns'],
            color='red', marker='*', s=300, label='Max Sharpe Ratio')
plt.scatter(optimal['min_volatility']['volatility'],
            optimal['min_volatility']['returns'],
            color='blue', marker='*', s=300, label='Min Volatility')

# Final chart settings
plt.title('Efficient Frontier - Smart Portfolio Optimizer')
plt.xlabel('Volatility (Risk)')
plt.ylabel('Expected Returns')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


# Display Optimal Portfolio Weights

print("Optimal Portfolio Weights:\n")

print("Max Sharpe Ratio Portfolio:")
for ticker, weight in zip(TICKERS, optimal['max_sharpe']['weights']):
    print(f"{ticker}: {weight:.2%}")

print("\nMinimum Volatility Portfolio:")
for ticker, weight in zip(TICKERS, optimal['min_volatility']['weights']):
    print(f"{ticker}: {weight:.2%}")
