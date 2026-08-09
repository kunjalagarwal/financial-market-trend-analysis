# Financial Market Trend Analysis

A Python-based financial market analysis project that uses historical market data to identify price trends, momentum, volatility patterns, and rule-based trading signals.

## Overview

This project analyses historical stock market data using Python and technical analysis indicators. It combines statistical analysis and visualisation to understand market behaviour and evaluate a basic moving-average trading strategy.

## Features

- Historical market data acquisition using Yahoo Finance
- Price and volume analysis
- Moving averages and exponential moving averages
- RSI momentum analysis
- MACD trend and momentum analysis
- Bollinger Band volatility analysis
- Bullish, bearish and neutral trend classification
- Rule-based BUY/SELL signal generation
- Moving-average crossover strategy backtesting
- Cumulative return analysis
- Annualized volatility calculation
- Sharpe ratio calculation
- Maximum drawdown analysis
- Market vs strategy performance comparison
- Indicator correlation analysis

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- yFinance
- Technical Analysis (`ta`)
- Jupyter Notebook

## Technical Indicators

### Simple Moving Average

The project calculates:

- SMA 20
- SMA 50
- SMA 200

These are used to identify short-, medium-, and long-term price trends.

### RSI

A 14-period Relative Strength Index is used to analyse market momentum and identify potentially overbought or oversold conditions.

### MACD

MACD is used to analyse momentum and trend direction using:

- MACD line
- Signal line
- Histogram

### Bollinger Bands

Bollinger Bands are used to study price volatility and identify periods of relatively high or low price dispersion.

## Trading Strategy

A basic moving-average crossover strategy is implemented.

### BUY Signal

Generated when:

SMA 20 crosses above SMA 50.

### SELL Signal

Generated when:

SMA 20 crosses below SMA 50.

The strategy is then compared against a simple buy-and-hold approach.

## Performance Metrics

The project evaluates the strategy using:

- Total market return
- Strategy return
- Annualized volatility
- Sharpe ratio
- Maximum drawdown
- Number of BUY signals
- Number of SELL signals

