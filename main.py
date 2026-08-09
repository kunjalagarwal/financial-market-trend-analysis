import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands

warnings.filterwarnings("ignore")

# CONFIGURATION

TICKER = "RELIANCE.NS"
START_DATE = "2021-01-01"
END_DATE = "2026-01-01"

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 1. DOWNLOAD MARKET DATA

print(f"\nDownloading data for {TICKER}...")

data = yf.download(
    TICKER,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True,
    progress=False
)

if data.empty:
    raise ValueError("No market data was downloaded.")


# Handle MultiIndex columns from yfinance

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data.dropna()

print("\nDataset shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())


# 2. DATA PREPROCESSING

data["Daily_Return"] = data["Close"].pct_change()

data["Daily_Volatility"] = data["Daily_Return"].rolling(20).std()

data["Cumulative_Return"] = (
    1 + data["Daily_Return"]
).cumprod() - 1

# 3. MOVING AVERAGES

data["SMA_20"] = data["Close"].rolling(window=20).mean()
data["SMA_50"] = data["Close"].rolling(window=50).mean()
data["SMA_200"] = data["Close"].rolling(window=200).mean()

data["EMA_20"] = data["Close"].ewm(
    span=20,
    adjust=False
).mean()


# 4. RSI

rsi_indicator = RSIIndicator(
    close=data["Close"],
    window=14
)

data["RSI"] = rsi_indicator.rsi()


# 5. MACD

macd_indicator = MACD(
    close=data["Close"],
    window_slow=26,
    window_fast=12,
    window_sign=9
)

data["MACD"] = macd_indicator.macd()
data["MACD_Signal"] = macd_indicator.macd_signal()
data["MACD_Histogram"] = macd_indicator.macd_diff()


# 6. BOLLINGER BANDS

bollinger = BollingerBands(
    close=data["Close"],
    window=20,
    window_dev=2
)

data["BB_Middle"] = bollinger.bollinger_mavg()
data["BB_Upper"] = bollinger.bollinger_hband()
data["BB_Lower"] = bollinger.bollinger_lband()

# 7. TREND CLASSIFICATION

def classify_trend(row):

    if pd.isna(row["SMA_50"]) or pd.isna(row["SMA_200"]):
        return "Insufficient Data"

    if (
        row["Close"] > row["SMA_50"]
        and row["SMA_50"] > row["SMA_200"]
    ):
        return "Bullish"

    elif (
        row["Close"] < row["SMA_50"]
        and row["SMA_50"] < row["SMA_200"]
    ):
        return "Bearish"

    else:
        return "Neutral"


data["Trend"] = data.apply(
    classify_trend,
    axis=1
)


# 8. TRADING SIGNAL GENERATION

data["Signal"] = 0

# Buy condition:
# Short-term MA crosses above long-term MA
buy_condition = (
    (data["SMA_20"] > data["SMA_50"])
    & (data["SMA_20"].shift(1) <= data["SMA_50"].shift(1))
)

# Sell condition:
# Short-term MA crosses below long-term MA
sell_condition = (
    (data["SMA_20"] < data["SMA_50"])
    & (data["SMA_20"].shift(1) >= data["SMA_50"].shift(1))
)

data.loc[buy_condition, "Signal"] = 1
data.loc[sell_condition, "Signal"] = -1


# 9. STRATEGY RETURNS

data["Strategy_Return"] = (
    data["Signal"].shift(1) * data["Daily_Return"]
)

data["Strategy_Cumulative_Return"] = (
    1 + data["Strategy_Return"].fillna(0)
).cumprod() - 1


# 10. PERFORMANCE METRICS

total_market_return = (
    data["Close"].iloc[-1] /
    data["Close"].iloc[0]
) - 1

strategy_return = (
    data["Strategy_Cumulative_Return"].iloc[-1]
)

annualized_volatility = (
    data["Daily_Return"].std() * np.sqrt(252)
)

strategy_volatility = (
    data["Strategy_Return"].std() * np.sqrt(252)
)

sharpe_ratio = (
    strategy_return / strategy_volatility
    if strategy_volatility != 0
    else 0
)

max_drawdown = (
    data["Strategy_Cumulative_Return"]
    .sub(
        data["Strategy_Cumulative_Return"].cummax()
    )
    .min()
)


# 11. PRINT RESULTS

print("\n" + "=" * 60)
print("FINANCIAL MARKET TREND ANALYSIS")
print("=" * 60)

print(f"\nTicker: {TICKER}")

print(
    f"\nPeriod: "
    f"{data.index.min().date()} → "
    f"{data.index.max().date()}"
)

print(
    f"\nInitial Price: "
    f"₹{data['Close'].iloc[0]:.2f}"
)

print(
    f"Final Price: "
    f"₹{data['Close'].iloc[-1]:.2f}"
)

print(
    f"\nMarket Return: "
    f"{total_market_return * 100:.2f}%"
)

print(
    f"Strategy Return: "
    f"{strategy_return * 100:.2f}%"
)

print(
    f"Annualized Volatility: "
    f"{annualized_volatility * 100:.2f}%"
)

print(
    f"Strategy Volatility: "
    f"{strategy_volatility * 100:.2f}%"
)

print(
    f"Sharpe Ratio: "
    f"{sharpe_ratio:.2f}"
)

print(
    f"Maximum Drawdown: "
    f"{max_drawdown * 100:.2f}%"
)

print(
    f"\nBuy Signals: "
    f"{(data['Signal'] == 1).sum()}"
)

print(
    f"Sell Signals: "
    f"{(data['Signal'] == -1).sum()}"
)


# 12. PRICE + MOVING AVERAGES

plt.figure(figsize=(14, 7))

plt.plot(
    data.index,
    data["Close"],
    label="Close Price",
    linewidth=1.5
)

plt.plot(
    data.index,
    data["SMA_20"],
    label="SMA 20",
    linewidth=1
)

plt.plot(
    data.index,
    data["SMA_50"],
    label="SMA 50",
    linewidth=1
)

plt.plot(
    data.index,
    data["SMA_200"],
    label="SMA 200",
    linewidth=1
)

plt.title(f"{TICKER} Price Trend and Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/moving_averages.png",
    dpi=300
)

plt.show()


# 13. BOLLINGER BANDS

plt.figure(figsize=(14, 7))

plt.plot(
    data.index,
    data["Close"],
    label="Close Price"
)

plt.plot(
    data.index,
    data["BB_Middle"],
    label="Middle Band"
)

plt.plot(
    data.index,
    data["BB_Upper"],
    label="Upper Band"
)

plt.plot(
    data.index,
    data["BB_Lower"],
    label="Lower Band"
)

plt.fill_between(
    data.index,
    data["BB_Lower"].values,
    data["BB_Upper"].values,
    alpha=0.15
)

plt.title(f"{TICKER} Bollinger Bands")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/bollinger_bands.png",
    dpi=300
)

plt.show()


# 14. RSI

plt.figure(figsize=(14, 5))

plt.plot(
    data.index,
    data["RSI"],
    label="RSI"
)

plt.axhline(
    70,
    linestyle="--",
    label="Overbought (70)"
)

plt.axhline(
    30,
    linestyle="--",
    label="Oversold (30)"
)

plt.title(f"{TICKER} RSI")
plt.xlabel("Date")
plt.ylabel("RSI")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/rsi.png",
    dpi=300
)

plt.show()


# 15. MACD

plt.figure(figsize=(14, 6))

plt.plot(
    data.index,
    data["MACD"],
    label="MACD"
)

plt.plot(
    data.index,
    data["MACD_Signal"],
    label="Signal Line"
)

plt.bar(
    data.index,
    data["MACD_Histogram"],
    alpha=0.3,
    label="Histogram"
)

plt.title(f"{TICKER} MACD")
plt.xlabel("Date")
plt.ylabel("MACD")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/macd.png",
    dpi=300
)

plt.show()


# 16. BUY / SELL SIGNALS

plt.figure(figsize=(14, 7))

plt.plot(
    data.index,
    data["Close"],
    label="Close Price"
)

buy_points = data[data["Signal"] == 1]

sell_points = data[data["Signal"] == -1]

plt.scatter(
    buy_points.index,
    buy_points["Close"],
    marker="^",
    s=80,
    label="BUY"
)

plt.scatter(
    sell_points.index,
    sell_points["Close"],
    marker="v",
    s=80,
    label="SELL"
)

plt.title(f"{TICKER} Trading Signals")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/trading_signals.png",
    dpi=300
)

plt.show()


# 17. MARKET VS STRATEGY PERFORMANCE

plt.figure(figsize=(14, 7))

plt.plot(
    data.index,
    data["Cumulative_Return"] * 100,
    label="Buy & Hold"
)

plt.plot(
    data.index,
    data["Strategy_Cumulative_Return"] * 100,
    label="Moving Average Strategy"
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.title("Market vs Trading Strategy Performance")

plt.xlabel("Date")
plt.ylabel("Cumulative Return (%)")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/strategy_performance.png",
    dpi=300
)

plt.show()

# 18. CORRELATION ANALYSIS

correlation_columns = [
    "Close",
    "Volume",
    "Daily_Return",
    "RSI",
    "MACD",
    "SMA_20",
    "SMA_50",
    "SMA_200"
]

correlation_matrix = data[
    correlation_columns
].corr()

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Market Indicator Correlation")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/correlation_matrix.png",
    dpi=300
)

plt.show()


# 19. SAVE PROCESSED DATA

data.to_csv(
    f"{OUTPUT_DIR}/market_analysis.csv"
)

print(
    "\nProcessed dataset saved to "
    "outputs/market_analysis.csv"
)

print("\nAnalysis completed successfully.")