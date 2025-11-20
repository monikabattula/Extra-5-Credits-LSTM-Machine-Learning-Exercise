#!/bin/bash
# Example script to run the LSTM forecasting

echo "LSTM Land Surface Temperature Forecasting"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Run the script
echo ""
echo "Running LSTM forecasting script..."
python lstm_lst_forecast.py

echo ""
echo "Done! Check the 'plots' directory for generated visualizations."

