# ANFIS-Volatility-Stock-Forecasting

Forecasting the next-5-day volatility of the S&P 500 (SPY, 2015-2025) with a first-order Takagi-Sugeno **ANFIS** (Adaptive Neuro-Fuzzy Inference System), written from scratch in NumPy, and comparing it with persistence, a training-mean forecast, a linear regression and an MLP.

Course project for ACIT4620 Computational Intelligence (OsloMet), Group 9, topic 3 (Hybrid AI).

**Research question:** How accurately can an 8-rule ANFIS forecast next-week volatility, while giving rules that can be read and interpreted?

## Main results (test set, 2024-2025)

| Model | Parameters | MAE | RMSE | R² |
|---|---|---|---|---|
| Training mean | 1 | 0.349 | 0.616 | 0.000 |
| Persistence | 0 | 0.366 | 0.625 | -0.028 |
| HAR-style linear regression | 4 | 0.324 | 0.550 | 0.205 |
| MLP (8 neurons) | 41 | **0.313** | **0.549** | **0.207** |
| ANFIS (8 rules) | 44 | 0.319 | 0.553 | 0.196 |

MAE and RMSE are plain numbers in percentage points of daily volatility (an MAE of 0.313 means the forecast is off by 0.313 points on average). R² is the share of the variation of next-week volatility explained by the forecast (1 minus the squared error divided by the variance of the actual values in the test period). It is a rescaling of the RMSE, so it ranks the models in the same order; the three learned models explain about a fifth of the variation. It is not the same as the R² of the Mincer-Zarnowitz regression, which first recalibrates the forecast.

The ANFIS is about 13% better than persistence (MAE) and as accurate as the MLP and the linear model (block-bootstrap intervals for the differences contain 0), not more accurate. Its value is the readable rule structure: a calm-market rule driven by 20-day volatility and a turbulent-market rule driven by 5-day volatility.

## Files

| File | What it is |
|---|---|
| `anfis_forecaster.ipynb` | Main notebook with explanations and results: data, features, split, baselines, MLP, ANFIS (class, gradient check, training), test comparison, robustness and extra analyses, rule interpretation |
| `anfis_forecaster.py` | The same analysis as a plain script (no Jupyter needed): runs top to bottom in about 10 seconds, prints all numbers and saves all figures of the report as PNG files |
| `sp500_daily.csv` | Raw SPY daily prices (not tracked by git, created or downloaded automatically, see "Data") |
| `features.csv` | Inputs and target, written by the notebook and the script (not tracked by git) |
| `figures/` | PNG figures written by the script |
| `report/` | Earlier LaTeX source of the report (`main.tex`) and its `figures/` |
| `01_data.ipynb` | Earlier Colab notebook for the data and baseline steps (not needed to reproduce the results) |

The notebook and the script contain the same analysis and give the same numbers. The notebook explains each step in text; the script is the compact version that is listed in the appendix of the report.

## Requirements

- **Language:** Python 3.11
- **Libraries** (versions used): NumPy 2.4, pandas 3.0, scikit-learn 1.9, Matplotlib 3.11. `yfinance` is optional and is only used by the script to download the price file when it is missing. Jupyter (ipykernel, JupyterLab) is only needed for the notebook. Other recent versions should also work.
- **Platform:** developed and tested on macOS (Apple silicon) in VS Code. Any OS with Python 3.11 works. No GPU is needed.
- **Run time:** about 10 seconds for the script and under 5 minutes for the whole notebook on a laptop.
- **Randomness:** all random choices are seeded (`np.random.seed(42)`, `random_state` for the MLP, `seed` for the ANFIS random starts), so a full run reproduces the reported numbers.

## How to run

```bash
git clone https://github.com/MobinMohamedAhmed/ANFIS-Volatility-Stock-Forecasting.git
cd ANFIS-Volatility-Stock-Forecasting

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib yfinance jupyterlab ipykernel

# Option A: the script
python anfis_forecaster.py                 # figures go to ./figures
python anfis_forecaster.py my_figures      # or to another folder

# Option B: the notebook (put sp500_daily.csv in this folder first, see "Data")
jupyter lab anfis_forecaster.ipynb
```

In the notebook, choose **Kernel > Restart Kernel and Run All Cells**. The cells must run in order from the top: one early cell writes `features.csv`, and later cells read it.

The script prints all numbers of the report to the terminal (data checks, descriptive statistics, MLP search, ANFIS training and checks, test results, robustness checks, rules), writes `features.csv`, and saves the figures as PNG files. To keep the output, use `python anfis_forecaster.py > results.txt`.

## Data

The script and the notebook read `sp500_daily.csv` from the project folder, with the columns `Date,Open,High,Low,Close,Volume`: SPY (an ETF that tracks the S&P 500) daily dividend-adjusted prices from 2015-01-02 to 2025-12-31 (2766 trading days). The file is not stored in git. **If it is missing and `yfinance` is installed, the script downloads it automatically** (`pip install yfinance`; it is a library that downloads Yahoo Finance data). If `yfinance` is missing, the script stops with a message. The notebook does not download anything: run the script once first, or create the file manually with the code below (in a notebook cell, install with `%pip install yfinance`, restart the kernel, then run it).

To create the file manually, run this once in the project folder:

```python
import yfinance as yf

df = yf.download("SPY", start="2015-01-01", end="2026-01-01", auto_adjust=True, progress=False)
df.columns = df.columns.get_level_values(0)
df = df[["Open", "High", "Low", "Close", "Volume"]]
df.index.name = "Date"
df.to_csv("sp500_daily.csv")
```

This reproduces our file (same 2766 rows, closing prices equal to within 0.001). Data providers can revise adjusted prices later, so tiny differences are possible.

Note: the project proposal names the `^GSPC` index through September 2026. We used SPY through 2025-12-31 instead, and the report states this.

## What the notebook and the script do

1. **Data and features:** data quality checks; log returns; inputs `abs_r` (today's absolute return), `vol5` and `vol20` (5- and 20-day RMS of returns); target = RMS of the next 5 returns. Saves `features.csv`. The models get returns and volatility instead of raw prices because prices trend (about 170 to 680 USD), so the test-period price levels would be unseen in training, while price direction is close to unpredictable and volatility clusters, which makes volatility the forecastable part.
2. **Descriptive statistics:** return distribution (skewness, kurtosis), autocorrelation of returns and squared returns (volatility clustering), correlations, statistics per period.
3. **Split:** chronological, train 2015-2021, validation 2022-2023, test 2024-2025 (last 5 rows of train and validation dropped to avoid overlapping targets). Inputs are standardised with training data only.
4. **Baselines and MLP:** training mean, persistence, MLP grid search on validation data, five random seeds.
5. **ANFIS:** `ANFIS` class (Gaussian membership functions, 8 grid rules, hybrid learning with least squares for the rule coefficients and gradient descent for the Gaussians), gradient check against finite differences, training with early stopping, learning-rate and random-start checks, rule-count experiment (8, 27, 64 rules), and an input ablation on validation data.
6. **Comparison on the test set (scored once):** HAR-style linear regression, MAE, RMSE and R², QLIKE, Mincer-Zarnowitz regression, errors by year and without the April 2025 shock, calm vs turbulent days, non-overlapping origins and block bootstrap.
7. **Interpretation:** membership functions, the eight rules, rule weights over time and by regime, walk-through of one calm and one turbulent day.

Figures written: `returns`, `target`, `price_splits`, `acf`, `learning_curve`, `test_forecasts`, `scatter`, `residuals`, `membership_functions` and `rule_weights` (all `.png`).

## Repository

https://github.com/MobinMohamedAhmed/ANFIS-Volatility-Stock-Forecasting