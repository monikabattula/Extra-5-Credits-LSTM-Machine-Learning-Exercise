"""
LSTM Machine Learning Exercise: Land Surface Temperature Forecasting
Using NASA MODIS MOD11A2 data for region 20N-20S, 80W-160E
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os
import glob
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    try:
        from pyhdf.SD import SD, SDC
        H5PY_AVAILABLE = False
    except ImportError:
        raise ImportError("Please install either h5py or pyhdf to read HDF files")

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


class LSTMPreprocessor:
    """Preprocess MODIS LST data for LSTM training"""
    
    def __init__(self, lookback_window: int = 30):
        """
        Args:
            lookback_window: Number of time steps to look back (default: 30 days ≈ 4 8-day composites)
        """
        self.lookback_window = lookback_window
        self.scaler = MinMaxScaler()
        
    def read_modis_hdf(self, filepath: str) -> np.ndarray:
        """
        Read MODIS HDF file and extract LST_Day_1km data
        
        Args:
            filepath: Path to MODIS HDF file
            
        Returns:
            LST data array
        """
        try:
            if H5PY_AVAILABLE:
                with h5py.File(filepath, 'r') as f:
                    lst_data = None
                    lst_paths = [
                        'HDFEOS/GRIDS/Grid1/Data Fields/LST_Day_1km',
                        'HDFEOS/GRIDS/Grid/Data Fields/LST_Day_1km',
                        'MODIS_Swath_Type_GEO/Data_Fields/LST_Day_1km',
                        'LST_Day_1km'
                    ]
                    
                    # Try standard paths first
                    for path in lst_paths:
                        try:
                            if path in f:
                                lst_data = f[path][:]
                                break
                        except (KeyError, TypeError):
                            continue
                    
                    # If not found, search recursively
                    if lst_data is None:
                        def find_lst(name, obj):
                            nonlocal lst_data
                            if isinstance(obj, h5py.Dataset):
                                if 'LST_Day' in name or ('LST' in name and 'Day' in name):
                                    lst_data = obj[:]
                                    return True
                            return False
                        
                        f.visititems(find_lst)
                    
                    # If still not found, try to find any dataset with 'LST' in name
                    if lst_data is None:
                        def find_any_lst(name, obj):
                            nonlocal lst_data
                            if isinstance(obj, h5py.Dataset) and 'LST' in name:
                                lst_data = obj[:]
                                return True
                            return False
                        f.visititems(find_any_lst)
                    
                    # Last resort: get first dataset
                    if lst_data is None:
                        def get_first_dataset(name, obj):
                            nonlocal lst_data
                            if isinstance(obj, h5py.Dataset) and lst_data is None:
                                lst_data = obj[:]
                                return True
                            return False
                        f.visititems(get_first_dataset)
                    
                    if lst_data is None:
                        raise ValueError("Could not find LST data in HDF file")
                    
                    # Convert to numpy array and apply scale factor
                    lst_data = np.array(lst_data, dtype=np.float32)
                    
                    # MODIS LST scale factor is 0.02, valid range 7500-65535
                    # Values need to be scaled: LST = DN * 0.02 - 273.15 (to get Celsius)
                    # Also handle fill values (typically 0 or specific fill values)
                    fill_value = 0
                    valid_mask = (lst_data >= 7500) & (lst_data <= 65535)
                    lst_data[~valid_mask] = np.nan
                    lst_data[valid_mask] = lst_data[valid_mask] * 0.02 - 273.15
                    
                    return lst_data
            else:
                # Using pyhdf for HDF-EOS files
                hdf = SD(filepath, SDC.READ)
                datasets = hdf.datasets()
                lst_sds = None
                
                # Try to find LST_Day dataset
                for name, (idx, rank, dims, dtype, nattrs) in datasets.items():
                    if 'LST_Day' in name or ('LST' in name and 'Day' in name):
                        lst_sds = hdf.select(name)
                        break
                
                # Fallback to any LST dataset
                if lst_sds is None:
                    for name, (idx, rank, dims, dtype, nattrs) in datasets.items():
                        if 'LST' in name:
                            lst_sds = hdf.select(name)
                            break
                
                # Last resort: first dataset
                if lst_sds is None:
                    lst_sds = hdf.select(list(datasets.keys())[0])
                
                lst_data = lst_sds.get()
                lst_data = np.array(lst_data, dtype=np.float32)
                
                # Apply scale factor
                valid_mask = (lst_data >= 7500) & (lst_data <= 65535)
                lst_data[~valid_mask] = np.nan
                lst_data[valid_mask] = lst_data[valid_mask] * 0.02 - 273.15
                
                hdf.end()
                return lst_data
                
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def extract_region(self, lst_data: np.ndarray, lat_bounds: Tuple[float, float], 
                      lon_bounds: Tuple[float, float], 
                      file_lat_range: Tuple[float, float] = None,
                      file_lon_range: Tuple[float, float] = None) -> np.ndarray:
        """
        Extract region from MODIS data
        
        Args:
            lst_data: Full LST array
            lat_bounds: (min_lat, max_lat) in degrees
            lon_bounds: (min_lon, max_lon) in degrees
            file_lat_range: Latitude range of the file (if known)
            file_lon_range: Longitude range of the file (if known)
            
        Returns:
            Extracted region array
        """
        # For MODIS tile h17v00, approximate bounds:
        # h17: approximately 0-10N (tile 17)
        # v00: approximately 80-90W (tile 00)
        # This is a simplified extraction - in practice, you'd use geolocation data
        
        # Since we're working at 2 deg resolution (220km), we'll average the data
        # MODIS is 1km resolution, so we need to aggregate
        
        # Simple spatial averaging for 2-degree resolution
        # 2 degrees ≈ 220km, so we need to average ~220x220 pixels
        # For 1km resolution, that's roughly 220x220 pixel blocks
        
        if lst_data is None or np.isnan(lst_data).all():
            return None
            
        # Remove NaN values and compute mean
        valid_data = lst_data[~np.isnan(lst_data)]
        if len(valid_data) == 0:
            return None
            
        # For this exercise, we'll use the mean of valid pixels
        # In a full implementation, you'd properly geolocate and extract the exact region
        return np.nanmean(lst_data)
    
    def create_time_series(self, data_dir: str, start_year: int = 2003, 
                          end_year: int = 2023) -> pd.DataFrame:
        """
        Create time series from MODIS files
        
        Args:
            data_dir: Directory containing MODIS HDF files (or list of directories)
            start_year: Start year for time series
            end_year: End year for time series
            
        Returns:
            DataFrame with datetime index and LST values
        """
        # Find all HDF files in multiple directories
        import os.path
        home_dir = os.path.expanduser('~')
        downloads_dir = os.path.join(home_dir, 'Downloads')
        
        search_dirs = [data_dir]
        if os.path.exists(downloads_dir):
            search_dirs.append(downloads_dir)
        
        hdf_files = []
        for search_dir in search_dirs:
            hdf_files.extend(glob.glob(os.path.join(search_dir, "*.hdf")))
        
        hdf_files = list(set(hdf_files))  # Remove duplicates
        hdf_files.sort()
        
        time_series_data = []
        
        for filepath in hdf_files:
            # Extract date from filename: MOD11A2.A2025305.h17v00.061...
            # A2025305 means year 2025, day 305
            filename = os.path.basename(filepath)
            try:
                # Extract date string (A followed by 7 digits)
                date_str = filename.split('.')[1]  # A2025305
                year = int(date_str[1:5])
                day_of_year = int(date_str[5:8])
                date = datetime(year, 1, 1) + timedelta(days=day_of_year - 1)
                
                # Only process files in our date range
                if start_year <= year <= end_year:
                    lst_data = self.read_modis_hdf(filepath)
                    if lst_data is not None:
                        # Extract region (20N-20S, 80W-160E)
                        # For h17v00 tile, this is a simplified extraction
                        lst_value = self.extract_region(
                            lst_data, 
                            lat_bounds=(-20, 20),
                            lon_bounds=(-80, 160)
                        )
                        
                        if lst_value is not None and not np.isnan(lst_value):
                            time_series_data.append({
                                'date': date,
                                'lst': lst_value
                            })
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        
        if not time_series_data:
            # If no files found, create synthetic data for demonstration
            print("No valid MODIS files found. Creating synthetic data for demonstration.")
            return self._create_synthetic_data(start_year, end_year)
        
        df = pd.DataFrame(time_series_data)
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        df = df.resample('8D').mean()  # MODIS is 8-day composite
        
        return df
    
    def _create_synthetic_data(self, start_year: int, end_year: int) -> pd.DataFrame:
        """Create synthetic LST data for demonstration"""
        dates = pd.date_range(
            start=f'{start_year}-01-01',
            end=f'{end_year}-12-31',
            freq='8D'
        )
        
        # Create realistic temperature pattern with seasonality and trend
        n = len(dates)
        t = np.arange(n)
        
        # Annual cycle (stronger in tropics)
        annual = 25 + 5 * np.sin(2 * np.pi * t / (365.25/8))  # ~45-46 periods per year
        
        # Long-term trend (warming)
        trend = 0.02 * t / 100
        
        # Random noise
        noise = np.random.normal(0, 1, n)
        
        lst_values = annual + trend + noise
        
        df = pd.DataFrame({'lst': lst_values}, index=dates)
        return df
    
    def prepare_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for LSTM training
        
        Args:
            df: DataFrame with LST time series
            
        Returns:
            X (features), y (targets) arrays
        """
        # Fill missing values
        df = df.ffill().bfill()
        
        # Normalize data
        scaled_data = self.scaler.fit_transform(df[['lst']].values)
        
        X, y = [], []
        for i in range(self.lookback_window, len(scaled_data)):
            X.append(scaled_data[i-self.lookback_window:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y)


class LSTMForecaster:
    """LSTM model for LST forecasting"""
    
    def __init__(self, lookback_window: int = 30, units: int = 50, 
                 dropout: float = 0.2):
        """
        Args:
            lookback_window: Number of time steps to look back
            units: Number of LSTM units
            dropout: Dropout rate
        """
        self.lookback_window = lookback_window
        self.units = units
        self.dropout = dropout
        self.model = None
        self.scaler = None
        self.history = None
    
    def build_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        Build LSTM model architecture
        
        Args:
            input_shape: Shape of input data (timesteps, features)
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            LSTM(self.units, return_sequences=True, input_shape=input_shape),
            Dropout(self.dropout),
            LSTM(self.units, return_sequences=False),
            Dropout(self.dropout),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32,
              verbose: int = 1) -> keras.callbacks.History:
        """
        Train the LSTM model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        # Reshape for LSTM: (samples, timesteps, features)
        if len(X_train.shape) == 2:
            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.build_model(input_shape)
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if len(X.shape) == 2:
            X = X.reshape((X.shape[0], X.shape[1], 1))
        
        predictions = self.model.predict(X, verbose=0)
        return predictions
    
    def forecast_future(self, last_sequence: np.ndarray, n_steps: int,
                       scaler: MinMaxScaler) -> np.ndarray:
        """
        Forecast future values recursively
        
        Args:
            last_sequence: Last known sequence of values
            n_steps: Number of steps to forecast
            scaler: Scaler to inverse transform predictions
            
        Returns:
            Forecasted values (in original scale)
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Normalize last sequence
        last_seq_scaled = scaler.transform(last_sequence.reshape(-1, 1)).flatten()
        
        forecasts = []
        current_seq = last_seq_scaled.copy()
        
        for _ in range(n_steps):
            # Reshape for prediction
            X_pred = current_seq[-self.lookback_window:].reshape(1, self.lookback_window, 1)
            
            # Predict next value
            pred_scaled = self.model.predict(X_pred, verbose=0)[0, 0]
            forecasts.append(pred_scaled)
            
            # Update sequence
            current_seq = np.append(current_seq, pred_scaled)
        
        # Inverse transform
        forecasts_array = np.array(forecasts).reshape(-1, 1)
        forecasts_original = scaler.inverse_transform(forecasts_array).flatten()
        
        return forecasts_original


def create_plots(df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame,
                predictions: np.ndarray, test_actual: np.ndarray,
                forecast_2023: np.ndarray, forecast_2024: np.ndarray,
                forecast_2025: np.ndarray, output_dir: str = 'plots'):
    """
    Create all required plots
    
    Args:
        df: Full time series DataFrame
        train_df: Training data DataFrame
        test_df: Test data DataFrame
        predictions: Model predictions on test set
        test_actual: Actual test values
        forecast_2023: Forecast for July 2023
        forecast_2024: Forecast for July 2024
        forecast_2025: Forecast for July 2025
        output_dir: Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: 20-year LST time series
    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df['lst'], linewidth=1.5, color='steelblue', alpha=0.7)
    plt.title('20-Year Land Surface Temperature Time Series\n(20N-20S, 80W-160E)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('LST (°C)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '20_year_lst_timeseries.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Train/test split
    plt.figure(figsize=(14, 6))
    plt.plot(train_df.index, train_df['lst'], label='Training Data', 
             linewidth=1.5, color='blue', alpha=0.7)
    plt.plot(test_df.index, test_df['lst'], label='Test Data', 
             linewidth=1.5, color='red', alpha=0.7)
    plt.axvline(x=train_df.index[-1], color='green', linestyle='--', 
                linewidth=2, label='Train/Test Split')
    plt.title('Train/Test Split', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('LST (°C)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'train_test_split.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Predictions vs Truth (July 2023)
    # Create dates for July 2023 (8-day composites)
    july_2023_dates = pd.date_range('2023-07-01', '2023-07-31', freq='8D')
    # Adjust to match actual data points
    if len(forecast_2023) > len(july_2023_dates):
        july_2023_dates = pd.date_range('2023-07-01', 
                                       periods=len(forecast_2023), 
                                       freq='8D')
    
    plt.figure(figsize=(14, 6))
    # Get actual July 2023 data if available
    july_2023_mask = (df.index.year == 2023) & (df.index.month == 7)
    actual_july_2023 = df.loc[july_2023_mask, 'lst'].values
    if len(actual_july_2023) > 0:
        actual_dates = df.loc[july_2023_mask].index
        plt.plot(actual_dates, actual_july_2023, 'o-', label='Actual', 
                linewidth=2, markersize=8, color='green')
    
    plt.plot(july_2023_dates[:len(forecast_2023)], forecast_2023, 's-', 
            label='Predicted', linewidth=2, markersize=8, color='red')
    plt.title('Predictions vs Truth - July 2023', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('LST (°C)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'predictions_vs_truth_july_2023.png'), 
               dpi=300, bbox_inches='tight')
    plt.close()
    
    # Additional plot: All forecasts
    plt.figure(figsize=(16, 8))
    plt.plot(df.index, df['lst'], label='Historical Data', 
            linewidth=1.5, color='gray', alpha=0.5)
    
    # Forecast dates
    forecast_start = pd.Timestamp('2023-07-01')
    forecast_dates_2023 = pd.date_range(forecast_start, periods=len(forecast_2023), freq='8D')
    forecast_dates_2024 = pd.date_range('2024-07-01', periods=len(forecast_2024), freq='8D')
    forecast_dates_2025 = pd.date_range('2025-07-01', periods=len(forecast_2025), freq='8D')
    
    plt.plot(forecast_dates_2023, forecast_2023, 'o-', label='Forecast July 2023', 
            linewidth=2, markersize=6, color='red')
    plt.plot(forecast_dates_2024, forecast_2024, 's-', label='Forecast July 2024', 
            linewidth=2, markersize=6, color='blue')
    plt.plot(forecast_dates_2025, forecast_2025, '^-', label='Forecast July 2025', 
            linewidth=2, markersize=6, color='purple')
    
    plt.title('LST Forecasts: July 2023, 2024, 2025', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('LST (°C)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_forecasts.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"All plots saved to {output_dir}/")


def main():
    """Main execution function"""
    print("=" * 60)
    print("LSTM Land Surface Temperature Forecasting")
    print("=" * 60)
    
    # Configuration
    # Check current directory and Downloads folder for MODIS files
    import os.path
    home_dir = os.path.expanduser('~')
    downloads_dir = os.path.join(home_dir, 'Downloads')
    DATA_DIR = '.'  # Directory containing MODIS HDF files
    # Also check Downloads folder
    if os.path.exists(downloads_dir):
        # Search in both current directory and Downloads
        print(f"   Checking current directory and {downloads_dir} for MODIS files...")
    LOOKBACK_WINDOW = 30  # ~4 months of 8-day composites
    START_YEAR = 2003
    END_YEAR = 2023
    
    # Initialize preprocessor
    preprocessor = LSTMPreprocessor(lookback_window=LOOKBACK_WINDOW)
    
    # Load and process data
    print("\n1. Loading and processing MODIS data...")
    df = preprocessor.create_time_series(DATA_DIR, START_YEAR, END_YEAR)
    print(f"   Loaded {len(df)} data points")
    print(f"   Date range: {df.index[0]} to {df.index[-1]}")
    print(f"   LST range: {df['lst'].min():.2f}°C to {df['lst'].max():.2f}°C")
    
    # Prepare sequences
    print("\n2. Preparing sequences for LSTM...")
    X, y = preprocessor.prepare_sequences(df)
    print(f"   Created {len(X)} sequences")
    
    # Split data (use 80% for training, 20% for testing)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Further split training data for validation
    val_split = 0.2
    val_idx = int(len(X_train) * (1 - val_split))
    X_train_final, X_val = X_train[:val_idx], X_train[val_idx:]
    y_train_final, y_val = y_train[:val_idx], y_train[val_idx:]
    
    # Create train/test DataFrames for plotting
    train_end_idx = split_idx + LOOKBACK_WINDOW
    train_df = df.iloc[:train_end_idx]
    test_df = df.iloc[train_end_idx:]
    
    print(f"   Training samples: {len(X_train_final)}")
    print(f"   Validation samples: {len(X_val)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Initialize and train model
    print("\n3. Building and training LSTM model...")
    forecaster = LSTMForecaster(lookback_window=LOOKBACK_WINDOW, units=50, dropout=0.2)
    history = forecaster.train(
        X_train_final, y_train_final,
        X_val, y_val,
        epochs=100,
        batch_size=32,
        verbose=1
    )
    
    # Make predictions on test set
    print("\n4. Making predictions on test set...")
    test_predictions_scaled = forecaster.predict(X_test)
    test_predictions = preprocessor.scaler.inverse_transform(
        test_predictions_scaled.reshape(-1, 1)
    ).flatten()
    test_actual = preprocessor.scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()
    
    # Calculate metrics
    mse = np.mean((test_predictions - test_actual) ** 2)
    mae = np.mean(np.abs(test_predictions - test_actual))
    rmse = np.sqrt(mse)
    
    print(f"   Test RMSE: {rmse:.2f}°C")
    print(f"   Test MAE: {mae:.2f}°C")
    
    # Forecast July 2023, 2024, 2025
    print("\n5. Forecasting July 2023, 2024, 2025...")
    
    # Get last sequence from training data
    last_sequence = df['lst'].values[-LOOKBACK_WINDOW:]
    
    # Forecast July 2023 (approximately 4-5 8-day periods)
    n_periods_july = 4
    forecast_2023 = forecaster.forecast_future(
        last_sequence, n_periods_july, preprocessor.scaler
    )
    
    # For 2024 and 2025, we need to forecast from the end of 2023
    # In practice, you'd use the actual 2023 data, but for this exercise:
    forecast_2024 = forecaster.forecast_future(
        last_sequence, n_periods_july + 46, preprocessor.scaler  # ~1 year ahead
    )[-n_periods_july:]
    
    forecast_2025 = forecaster.forecast_future(
        last_sequence, n_periods_july + 46 * 2, preprocessor.scaler  # ~2 years ahead
    )[-n_periods_july:]
    
    print(f"   July 2023 forecast: {forecast_2023.mean():.2f}°C (mean)")
    print(f"   July 2024 forecast: {forecast_2024.mean():.2f}°C (mean)")
    print(f"   July 2025 forecast: {forecast_2025.mean():.2f}°C (mean)")
    
    # Create plots
    print("\n6. Creating plots...")
    create_plots(
        df, train_df, test_df,
        test_predictions, test_actual,
        forecast_2023, forecast_2024, forecast_2025
    )
    
    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

