# Forecasting Short-Term Stock Volatility and Its Uncertainty from Order Book Data

MIS 382N Advanced Machine Learning, Fall 2026, Group 6: Sofia Carballo, Jonathan Choi, Logan Crider, Rohan Rali, Druvakumar Valugubelly.

We use the Kaggle *Optiver Realized Volatility Prediction* data (112 stocks, 3,830 ten-minute windows, 428,932 stock-window rows) to forecast the next ten minutes of realized volatility and to attach a calibrated 80% prediction interval to each forecast.

- Blog report: link to be added
- Competition data: https://www.kaggle.com/competitions/optiver-realized-volatility-prediction

## Repository contents

| Folder | What is in it |
|---|---|
| `notebooks/` | The Google Colab notebooks, in the order they were run |
| `data/` | `splits.csv` (assigns every window to train, calibration or test) and `development_splits.csv` (fit/validation split inside the training windows) |
| `results/` | Small result tables written by the notebooks (validation and test RMSPE, interval coverage, grouped cross-validation, calibration settings) |
| `results/final_outputs/`, `results/extension_final_outputs/` | Summary tables and figures for the baseline, LightGBM and MLP models |
| `results/extension_levels_5_7/` | Tables and figures for the mixture of experts, 1D CNN, cross-stock Transformer and TimesFM-3 experiments |
| `results/report_improvements/` | Tables written by notebook 06: improved LightGBM grid, paired bootstrap, interval calibration, per-stock coverage, decision analysis |

## Notebooks

| Notebook | What it does |
|---|---|
| `01_Optiver_Data_Split` | Book features, persistence baselines, ridge, lasso, random forest and LightGBM, grouped cross-validation, LightGBM quantile intervals and their conformal calibration |
| `02_Optiver_Trade_Features_MLP` | Trade features, book-plus-trade LightGBM, stock-embedding MLP and its three-seed ensemble, final test evaluation for Levels 1 to 4 |
| `03_Optiver_Extension_L5_L6` | Ten-second sequences, mixture of experts, 1D CNN, quantile heads, MC dropout, regime calibration, decision analysis (GPU) |
| `04_Optiver_Extension_L7_Stock_Transformer` | Cross-stock Transformer, isolated-stock ablation and its bootstrap (GPU) |
| `05_Optiver_Extension_TimesFM` | Zero-shot TimesFM-3 forecasts and their recalibration |
| `06_Optiver_Report_Improvements` | Improved LightGBM (stock ID, window context, RMSPE-weighted loss), paired bootstrap over test windows, two-sided and regime-aware conformal calibration, per-stock coverage and the blog figures (CPU only; reuses the saved outputs of notebooks 02 to 05) |

## How to run

The notebooks run in Google Colab and read and write one project folder, `/content/drive/MyDrive/Optiver_Project`, on Google Drive.

1. Download `train.csv`, `book_train.parquet` and `trade_train.parquet` from the Kaggle competition page (we do not redistribute them) and place them in that folder together with `data/splits.csv`.
2. Run the notebooks in numerical order. Each saves its intermediate results (CSV, parquet, model files) to the project folder for the next one. Notebook 06 needs the saved files of notebooks 02 to 05 and the book data of one stock, and runs in a few minutes on a laptop CPU; set the `OPT_PROJECT` environment variable to your project folder if it is not the Drive path above.
3. Random seeds are fixed (42, 123 and 2026 for model training; 2026 for the calibration sample).

## Main results (test set, 575 windows, RMSPE, lower is better)

| Model | RMSPE |
|---|---|
| Persistence | 0.340 |
| Scaled persistence | 0.282 |
| LightGBM, book + trade | 0.261 |
| MLP ensemble | 0.248 |
| Mixture of experts, K = 2 | 0.244 |
| Transformer, stocks isolated | 0.247 |
| Transformer, cross-stock attention | 0.231 |
| LightGBM, stock ID + window context + RMSPE-weighted loss (notebook 06) | 0.223 |

The notebook 06 experiments were designed after earlier test results had been seen, so the test partition is not untouched for them. Their configurations were selected on the validation split only. The paired bootstrap puts the gap between the improved LightGBM and the Transformer at 0.007 (95% interval 0.003 to 0.011).

See the blog report for the full discussion, intervals and limitations.

## Not included

Raw competition data, trained model files, large prediction files and intermediate parquet files are not in this repository because of their size. The notebooks regenerate them.

## Use of AI tools

ChatGPT helped draft and debug code in notebooks 01 and 02. Claude (Anthropic) wrote and ran notebooks 03 to 05, helped write notebook 06, and helped with the report. TimesFM-3 is a pretrained model from Google Research used without modification. The team defined the questions, chose the models and splits, and checked the outputs.
