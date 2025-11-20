# Quick Start Guide

## Using Your MODIS File

If you have the file `MOD11A2.A2025305.h17v00.061.2025316233516.hdf`:

1. **Place the file** in the `lstm_project` directory (same folder as `lstm_lst_forecast.py`)

2. **For a single file**: The script will automatically detect and process it. However, for a complete 20-year time series, you'll need multiple MODIS files covering the period 2003-2023.

3. **If you only have one file**: The script will create synthetic data for the full 20-year period for demonstration, but you can modify the code to work with just the available data.

## Running the Code

### Option 1: Using the shell script (recommended)
```bash
cd lstm_project
./run_example.sh
```

### Option 2: Manual setup
```bash
cd lstm_project
pip install -r requirements.txt
python lstm_lst_forecast.py
```

## Expected Output

After running, you should see:

1. **Console output** showing:
   - Data loading progress
   - Model training progress
   - Test metrics (RMSE, MAE)
   - Forecast values for July 2023, 2024, 2025

2. **Plots directory** with 4 PNG files:
   - `20_year_lst_timeseries.png` - Full 20-year time series
   - `train_test_split.png` - Visualization of train/test split
   - `predictions_vs_truth_july_2023.png` - Predictions vs actual for July 2023
   - `all_forecasts.png` - All forecasts together

## Understanding the File Name

`MOD11A2.A2025305.h17v00.061.2025316233516.hdf` breaks down as:
- `MOD11A2`: MODIS Terra 8-day LST product
- `A2025305`: Acquisition date (Year 2025, Day 305 = November 1, 2025)
- `h17v00`: MODIS tile (horizontal tile 17, vertical tile 0)
- `061`: Collection version
- `2025316233516`: Processing timestamp

## Notes

- The script handles HDF files automatically using either `h5py` or `pyhdf`
- If no MODIS files are found, synthetic data will be generated for demonstration
- The model uses early stopping to prevent overfitting
- All plots are saved in high resolution (300 DPI)

## Troubleshooting

**Issue**: "Could not find LST data in HDF file"
- **Solution**: The HDF structure might be different. Check the file structure using:
  ```python
  import h5py
  f = h5py.File('your_file.hdf', 'r')
  print(list(f.keys()))
  f.visit(lambda x: print(x))
  ```

**Issue**: Out of memory errors
- **Solution**: Reduce `LOOKBACK_WINDOW` or `batch_size` in the code

**Issue**: Import errors
- **Solution**: Make sure all packages are installed: `pip install -r requirements.txt`

