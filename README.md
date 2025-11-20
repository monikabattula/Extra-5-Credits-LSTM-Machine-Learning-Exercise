# LSTM Machine Learning Exercise: Land Surface Temperature Forecasting

This project implements a univariate LSTM time-series model to forecast Land Surface Temperature (LST) for the region 20N-20S and 80W-160E using NASA's MODIS (MOD11A2) satellite data.

## Overview

- **Dataset**: NASA MODIS LST (MOD11A2 or MYD11A2)
  - 8-day composite surface temperature
  - 1 km resolution (global)
  - Variables: LST_Day_1km or LST_Night_1km
- **Region**: 20N-20S, 80W-160E at 2 deg resolution (220km)
- **Time Period**: 20-year time series (2003-2023)
- **Forecast Targets**: July 2023, July 2024, and July 2025

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

1. Place your MODIS HDF files in the same directory as the script, or update the `DATA_DIR` variable in `main()`.

2. If you have the specific file mentioned (`MOD11A2.A2025305.h17v00.061.2025316233516.hdf`), place it in the data directory.

3. Run the script:

```bash
python lstm_lst_forecast.py
```

## Output

The script generates:

1. **20-year LST time series plot** (`plots/20_year_lst_timeseries.png`)
2. **Train/test split visualization** (`plots/train_test_split.png`)
3. **Predictions vs Truth for July 2023** (`plots/predictions_vs_truth_july_2023.png`)
4. **All forecasts visualization** (`plots/all_forecasts.png`)

## Model Architecture

- **LSTM Layers**: 2 layers with 50 units each
- **Dropout**: 0.2 for regularization
- **Lookback Window**: 30 time steps (~4 months of 8-day composites)
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error (MSE)

## Data Processing

1. **HDF File Reading**: Automatically detects and reads LST_Day_1km data from MODIS HDF files
2. **Region Extraction**: Extracts and averages data for the specified region
3. **Time Series Creation**: Creates 8-day composite time series
4. **Normalization**: MinMax scaling for LSTM training
5. **Sequence Preparation**: Creates sliding window sequences for time-series prediction

## Notes

- If no MODIS files are found, the script will generate synthetic data for demonstration purposes
- The model uses early stopping and learning rate reduction for optimal training
- Forecasts are generated recursively using the trained model

## File Structure

```
lstm_project/
├── lstm_lst_forecast.py  # Main script
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── plots/                # Generated plots (created automatically)
```

## Troubleshooting

- **HDF Reading Issues**: Ensure you have either `h5py` or `pyhdf` installed
- **Memory Issues**: Reduce the lookback window or batch size if you encounter memory errors
- **No Data Found**: The script will create synthetic data if no MODIS files are detected

