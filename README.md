# Sales Prediction System

A comprehensive machine learning application for predicting sales using multiple datasets and various ML models.

## Features

### Datasets Used
- **orders.csv**: Sales transaction data with dates and amounts
- **accounts.csv**: Customer account information
- **sales_reps.csv**: Sales representative details
- **region.csv**: Regional information
- **web_events.csv**: Web activity tracking

### Feature Engineering
The system automatically performs extensive feature engineering:
- **Date Features**: day, month, year, dayofweek, quarter, week, is_weekend
- **Aggregated Features**: web event counts, primary channel
- **Geographic Features**: latitude, longitude
- **Sales Metrics**: standard_qty, gloss_qty, poster_qty, total amounts

### Machine Learning Models

#### 1. **Linear Regression**
- Simple baseline model
- Fast training and prediction
- Good for understanding linear relationships

#### 2. **Random Forest**
- Ensemble learning method
- Handles non-linear relationships
- Provides feature importance
- Resistant to overfitting

#### 3. **XGBoost**
- Gradient boosting framework
- High performance and accuracy
- Feature importance analysis
- Handles missing values

#### 4. **Gradient Boosting**
- Sequential ensemble method
- Strong predictive power
- Feature importance ranking

#### 5. **Prophet (Time Series)**
- Developed by Facebook
- Handles seasonality and trends
- Automatic detection of holidays
- Robust to missing data

#### 6. **LSTM (Deep Learning)**
- Recurrent Neural Network
- Captures long-term dependencies
- Advanced time series prediction
- Handles complex patterns

## Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify Data Files
Ensure all CSV files are in the `1.archive/` directory:
- orders.csv
- accounts.csv
- sales_reps.csv
- region.csv
- web_events.csv

## Usage

### Basic Usage
```python
from app import SalesPredictionModel

# Initialize the model
model = SalesPredictionModel(data_path='1.archive/')

# Load and prepare data
model.load_data()
model.feature_engineering()
model.prepare_features(target='total_amt_usd')
model.split_data()

# Train specific models
model.train_linear_regression()
model.train_random_forest()
model.train_xgboost()

# Compare all models
comparison = model.compare_models()
```

### Run All Models
```python
# Simply run the main function
python app.py
```

This will:
1. Load all datasets
2. Perform feature engineering
3. Train all 6 models
4. Display performance metrics
5. Compare models and identify the best one

### Make Predictions
```python
# After training models
predictions = model.predict('Random Forest', X_new)
```

## Model Evaluation Metrics

Each model is evaluated using:
- **R² Score**: Coefficient of determination (higher is better)
- **RMSE**: Root Mean Squared Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)

## Output Example

```
==============================================================
MODEL COMPARISON SUMMARY
==============================================================
           Model  Test R²  Test RMSE  Test MAE
 Linear Regression   0.8234   1234.56    987.65
    Random Forest   0.9123    876.54    654.32
          XGBoost   0.9234    789.12    598.76
Gradient Boosting   0.9187    812.34    623.45
          Prophet   0.8567   1023.45    834.56
             LSTM   0.8934    934.23    723.45

🏆 Best Model: XGBoost
```

## Model Selection Guide

- **Linear Regression**: Use for quick baseline and interpretability
- **Random Forest**: Best for balanced performance and feature importance
- **XGBoost**: Best overall performance for structured data
- **Gradient Boosting**: Alternative to XGBoost with similar performance
- **Prophet**: Best for pure time series forecasting with seasonality
- **LSTM**: Best for complex temporal patterns and long sequences

## Advanced Features

### Custom Target Variable
```python
model.prepare_features(target='standard_amt_usd')  # Predict standard sales only
```

### Adjust Model Parameters
```python
model.train_random_forest(n_estimators=200, max_depth=15)
model.train_xgboost(learning_rate=0.05, n_estimators=150)
model.train_lstm(epochs=100, batch_size=64, lookback=60)
```

### Feature Importance
```python
# Get feature importance from tree-based models
rf_importance = model.models['Random Forest']['feature_importance']
print(rf_importance)
```

## Troubleshooting

### Prophet Installation Issues
If Prophet fails to install:
```bash
# On Windows
conda install -c conda-forge prophet

# On Linux/Mac
pip install pystan==2.19.1.1
pip install prophet
```

### TensorFlow/Keras Issues
```bash
# Install specific version
pip install tensorflow==2.10.0
```

### Memory Issues
If you encounter memory errors with large datasets:
- Reduce the number of trees in Random Forest/XGBoost
- Use smaller batch sizes for LSTM
- Sample the data before training

## Project Structure
```
A-Gravity/
├── app.py                 # Main application
├── requirements.txt       # Dependencies
├── README.md             # This file
└── 1.archive/            # Data directory
    ├── orders.csv
    ├── accounts.csv
    ├── sales_reps.csv
    ├── region.csv
    └── web_events.csv
```

## Future Enhancements
- Web interface with Flask/Streamlit
- Real-time prediction API
- Automated hyperparameter tuning
- Model deployment with Docker
- Interactive visualizations
- A/B testing framework

## License
MIT License

## Author
Nityam A. Patel
Created for sales prediction and forecasting analysis
