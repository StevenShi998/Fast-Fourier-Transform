# FFT for Cycle Detection and Trend Analysis: US Retail Sales Seasonality

## Project Introduction

This project uses **FRED Advance Retail Sales — not seasonally adjusted (RSXFSN)** to answer a practical marketing and business question: *What are the dominant cycles in US retail sales, and how can FFT isolate them to support campaign planning, inventory decisions, and forecasting?* The notebook applies **Fast Fourier Transform (FFT)** and **low-pass filtering** in the frequency domain to identify the annual (12-month) seasonal cycle, separate it from noise, and derive actionable business insights.

### Code in Jupyter Notebook

Link: [FFT.ipynb](FFT.ipynb)

### Project Dataset

- **Source**: [FRED — Advance Retail Sales: Retail and Food Services, Not Seasonally Adjusted (RSXFSN)](https://fred.stlouisfed.org/series/RSXFSN)
- Monthly, not seasonally adjusted, in millions of dollars. Data in this repo: `data/RSXFSN.csv`.

## Objective

The objective is to apply **FFT-based spectral analysis** and **low-pass filtering** to raw (not pre-smoothed) US retail sales data: identify the dominant annual cycle in the power spectrum, then reconstruct a smoothed series that retains trend and seasonality while removing short-term noise. The goal is to support **data-driven marketing and business decisions**—turning noisy monthly data into clear, interpretable patterns for campaign timing, budget allocation, and forecasting.

## Tools and Technologies Used

| Tools and Technologies | Documentation |
| ---------------------- | ------------- |
| Languages              | [Python](https://www.python.org/) |
| Libraries              | [Pandas](https://pandas.pydata.org/) [NumPy](https://numpy.org/) [Matplotlib](https://matplotlib.org/) |
| Tools                  | [Jupyter](https://jupyter.org/) |

**Skill highlights:**

- **Time series (pandas)**: Load FRED-style CSV, parse dates, set datetime index, drop missing values, extract 1D series for FFT.
- **Spectral analysis (NumPy)**: FFT, power spectral density (PSD), frequency axis construction, and identification of dominant frequency peaks (e.g., annual cycle at 1/12 cycles/month).
- **Filtering**: Linear detrending before FFT (to avoid boundary wrap-around artifacts), frequency-domain low-pass filter (retain annual cycle and below), inverse FFT to reconstruct smoothed series, trend added back.
- **Visualization**: Time-domain plots (raw vs smoothed), annotated PSD with dominant cycle marked.
- **Business interpretation**: Translating frequency-domain findings into marketing and operations recommendations.

### Code highlights

**Load RSXFSN and prepare series.** From [FFT.ipynb](FFT.ipynb), section "Real-world application".

```python
import pandas as pd
df = pd.read_csv('data/RSXFSN.csv')
df['DATE'] = pd.to_datetime(df['observation_date'])
df = df.set_index('DATE').sort_index()[['RSXFSN']].dropna()
y = df['RSXFSN'].values
dates = df.index
```

**FFT, annotated PSD, and low-pass filter (retaining annual cycle).** From [FFT.ipynb](FFT.ipynb).

```python
n = len(y)
dt = 1  # one sample per month
# Detrend to remove linear trend so annual cycle dominates the PSD
trend = np.linspace(y[0], y[-1], n)
y_detrend = y - trend
fhat = np.fft.fft(y_detrend)
freq = (1 / (n * dt)) * np.arange(n)
PSD = fhat * np.conj(fhat) / n

# Annual cycle sits at index k ≈ n/12 ≈ 34
# k_cutoff = 40 keeps the annual cycle and removes higher-frequency noise
k_cutoff = 40
fhat_low = fhat.copy()
fhat_low[k_cutoff : n - k_cutoff] = 0
smoothed = trend + np.fft.ifft(fhat_low).real  # add trend back
```

## Executive Summary

- **Data**: US Advance Retail Sales (FRED RSXFSN), 409 monthly observations (1992–2026), not seasonally adjusted, stored as `data/RSXFSN.csv`.
- **Method**: Linear detrend → FFT → power spectral density → low-pass filter (retain frequencies up to ~3.3 cycles/year) → inverse FFT → add trend back.
- **Finding**: The PSD reveals a sharp dominant peak at **frequency = 1/12 cycles per month** — a clear annual seasonal cycle. The FFT-smoothed series cleanly tracks this seasonality while removing month-to-month noise.
- **Business strategy**: (1) Concentrate marketing spend in Q4 to align with the annual demand peak. (2) Use the 12-month cycle to plan inventory and supply chain lead times. (3) Subtract the seasonal component from actual results to benchmark true underlying growth. (4) Build forecasting models that explicitly model the annual cycle for more accurate retail and budget planning.

![Power spectral density — dominant annual cycle (RSXFSN)](pictures/rsxfsn_psd.png)  
*PSD with the annual cycle (1/12 ≈ 0.083 cycles/month) marked in red.*

![US Retail Sales: raw vs FFT-smoothed](pictures/rsxfsn_raw_vs_smoothed.png)  
*Raw monthly sales (noisy) vs FFT-smoothed series retaining trend and annual seasonality.*

For full detail and reproducibility, see [FFT.ipynb](FFT.ipynb).
