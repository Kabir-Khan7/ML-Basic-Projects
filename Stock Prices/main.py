import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from polygon import RESTClient
from datetime import datetime

# Step 1: Fetch real-world stock data for 5 companies using Polygon
tickers = ['KO', 'PEP', 'TSLA', 'AAPL', 'MSFT']  # Coca Cola, Pepsi, Tesla, Apple, Microsoft
client = RESTClient()  # API key should be configured via env var POLYGON_API_KEY; or pass api_key="your_key"
start_date = '2020-01-01'
end_date = datetime.now().strftime('%Y-%m-%d')  # Up to current date

# Fetch data for each ticker and combine into one DataFrame
dfs = []
for ticker in tickers:
    aggs = client.get_aggs(ticker, 1, 'day', start_date, end_date)
    data = {
        'date': [datetime.fromtimestamp(agg.timestamp / 1000).date() for agg in aggs],
        'open': [agg.open for agg in aggs],
        'high': [agg.high for agg in aggs],
        'low': [agg.low for agg in aggs],
        'close': [agg.close for agg in aggs],
        'volume': [agg.volume for agg in aggs],
        'ticker': [ticker] * len(aggs)
    }
    df_ticker = pd.DataFrame(data)
    dfs.append(df_ticker)

df = pd.concat(dfs, ignore_index=True)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['ticker', 'date']).reset_index(drop=True)

# Add features: SMA_5, momentum (group by ticker)
df['sma_5'] = df.groupby('ticker')['close'].rolling(window=5).mean().reset_index(0, drop=True)
df['sma_5'] = df['sma_5'].fillna(df['close'])  # Fill initial NaNs with close
df['momentum'] = df.groupby('ticker')['close'].diff().reset_index(0, drop=True).fillna(0)
# Target: Next day's close (shift within ticker)
df['next_close'] = df.groupby('ticker')['close'].shift(-1).reset_index(0, drop=True)
# Fill last next_close with current close for each ticker (no future data)
last_indices = df.groupby('ticker').tail(1).index
df.loc[last_indices, 'next_close'] = df.loc[last_indices, 'close']

# Handle any remaining NaNs (though should be minimal)
df = df.dropna()

# Step 2: Explore Data
print('Dataset shape:', df.shape)
print('\nHead of DataFrame (first 10 rows):')
print(df.head(10).to_string(index=False))  # Proper table format in terminal
print('\nStatistical Summary:')
print(df.describe().to_string())  # Summary in table format

# For filtering: Example - filter by ticker and print
for ticker in tickers:
    print(f'\nFiltered Data for {ticker} (first 5 rows):')
    print(df[df['ticker'] == ticker].head().to_string(index=False))

# Visualization 1: Line plot of closing prices over time for all tickers
plt.figure(figsize=(12, 6))
for ticker in tickers:
    ticker_df = df[df['ticker'] == ticker]
    plt.plot(ticker_df['date'], ticker_df['close'], label=ticker)
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.title('Stock Closing Prices Over Time for Selected Companies')
plt.legend()
plt.show()

# Visualization 2: Histogram of daily momentum (returns) across all stocks
plt.figure(figsize=(10, 6))
plt.hist(df['momentum'], bins=50, color='green', edgecolor='black')
plt.xlabel('Daily Momentum (Price Change)')
plt.ylabel('Frequency')
plt.title('Distribution of Daily Stock Momentum Across All Companies')
plt.show()

# Step 3: Preprocess
# One-hot encode ticker
df = pd.get_dummies(df, columns=['ticker'], drop_first=True)
# Features (X) and target (y) - drop date as it's not numerical
X = df.drop(['date', 'next_close'], axis=1).astype(float)
y = df['next_close']
# Add constant for intercept
X = sm.add_constant(X)

# Step 4: Split into train/test (80/20, but since time series, chronological overall)
train_size = int(0.8 * len(df))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Step 5: Train Model (Linear Regression)
model = sm.OLS(y_train, X_train)
results = model.fit()
print('\nModel Summary:')
print(results.summary())  # Model details in table-like output

# Step 6: Predict and Evaluate
y_pred = results.predict(X_test)
mae = np.mean(np.abs(y_test - y_pred))
rmse = np.sqrt(np.mean((y_test - y_pred)**2))
print('\nEvaluation Metrics:')
print(f'MAE: {mae:.2f}')
print(f'RMSE: {rmse:.2f}')

# Visualization 3: Actual vs Predicted next close prices (scatter for all)
plt.figure(figsize=(12, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='red')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'b--')  # Perfect prediction line
plt.xlabel('Actual Next Close')
plt.ylabel('Predicted Next Close')
plt.title('Actual vs Predicted Next Day Stock Prices Across All Companies')
plt.show()

# Bonus: Interactive filtering example (run in Jupyter for interactivity; here, static)
# For terminal/matplotlib, users can zoom in plots for 'filtering' by date/price range