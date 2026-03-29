# Sales Prediction Project - Quick Start Guide

## 📋 Overview
This project provides a complete sales prediction system with 6 different machine learning models to choose from.

## 🚀 Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application

#### Option A: Train All Models (Recommended for first run)
```bash
python app.py
```

#### Option B: Interactive Mode (Choose specific models)
```bash
python example_usage.py
```

#### Option C: Quick Comparison
```bash
python example_usage.py --quick
```

#### Option D: Batch Mode (Train specific models)
```bash
# Train models 1, 2, and 3 (Linear Regression, Random Forest, XGBoost)
python example_usage.py --batch 1,2,3
```

## 📊 Available Models

| # | Model | Best For | Speed | Accuracy |
|---|-------|----------|-------|----------|
| 1 | Linear Regression | Baseline, Interpretability | ⚡⚡⚡ | ⭐⭐ |
| 2 | Random Forest | General Purpose | ⚡⚡ | ⭐⭐⭐⭐ |
| 3 | XGBoost | Best Overall Performance | ⚡⚡ | ⭐⭐⭐⭐⭐ |
| 4 | Gradient Boosting | High Accuracy | ⚡⚡ | ⭐⭐⭐⭐ |
| 5 | Prophet | Time Series with Seasonality | ⚡ | ⭐⭐⭐ |
| 6 | LSTM | Complex Patterns | ⚡ | ⭐⭐⭐⭐ |

## 💡 Usage Examples

### Example 1: Train a Single Model
```python
from app import SalesPredictionModel

# Initialize
model = SalesPredictionModel()
model.load_data()
model.feature_engineering()
model.prepare_features()
model.split_data()

# Train XGBoost only
model.train_xgboost()
```

### Example 2: Compare Multiple Models
```python
from app import SalesPredictionModel

model = SalesPredictionModel()
model.load_data()
model.feature_engineering()
model.prepare_features()
model.split_data()

# Train multiple models
model.train_linear_regression()
model.train_random_forest()
model.train_xgboost()

# Compare performance
comparison = model.compare_models()
```

### Example 3: Make Predictions
```python
# After training a model
import pandas as pd

# Prepare new data (must have same features as training data)
X_new = pd.DataFrame({
    'day': [15],
    'month': [6],
    'year': [2024],
    'dayofweek': [3],
    'quarter': [2],
    'week': [24],
    'is_weekend': [0],
    'standard_qty': [100],
    'gloss_qty': [20],
    'poster_qty': [10],
    'total': [130],
    'web_event_count': [5],
    'name_region_encoded': [1],
    'primary_channel_encoded': [0],
    'lat': [40.5],
    'long': [-75.5]
})

# Make prediction
predictions = model.predict('XGBoost', X_new)
print(f"Predicted Sales: ${predictions[0]:.2f}")
```

## 📈 Understanding the Output

### Model Metrics Explained

- **R² Score (0-1)**: How well the model explains variance
  - 0.9+ = Excellent
  - 0.8-0.9 = Very Good
  - 0.7-0.8 = Good
  - <0.7 = Needs Improvement

- **RMSE (Root Mean Squared Error)**: Average prediction error in dollars
  - Lower is better
  - Compare across models

- **MAE (Mean Absolute Error)**: Average absolute error
  - Lower is better
  - More interpretable than RMSE

### Sample Output
```
==============================================================
MODEL COMPARISON SUMMARY
==============================================================
           Model  Test R²  Test RMSE  Test MAE
 Linear Regression   0.8234   1234.56    987.65
    Random Forest   0.9123    876.54    654.32
          XGBoost   0.9234    789.12    598.76

🏆 Best Model: XGBoost
```

## 🎯 Feature Engineering Details

The system automatically creates these features:

### Date Features
- `day`: Day of month (1-31)
- `month`: Month (1-12)
- `year`: Year
- `dayofweek`: Day of week (0=Monday, 6=Sunday)
- `quarter`: Quarter (1-4)
- `week`: Week of year (1-52)
- `is_weekend`: Binary (0=weekday, 1=weekend)

### Sales Features
- `standard_qty`: Standard product quantity
- `gloss_qty`: Gloss product quantity
- `poster_qty`: Poster product quantity
- `total`: Total quantity

### Customer Features
- `web_event_count`: Number of web events per account
- `primary_channel`: Most used web channel
- `lat`, `long`: Geographic coordinates
- `name_region_encoded`: Encoded region name

## 🔧 Customization

### Change Target Variable
```python
# Predict standard sales instead of total sales
model.prepare_features(target='standard_amt_usd')
```

### Adjust Model Parameters
```python
# Random Forest with more trees
model.train_random_forest(n_estimators=200, max_depth=15)

# XGBoost with different learning rate
model.train_xgboost(learning_rate=0.05, n_estimators=150)

# LSTM with more epochs
model.train_lstm(epochs=100, batch_size=64, lookback=60)
```

## 📁 Project Structure
```
A-Gravity/
├── app.py                    # Main application with all models
├── example_usage.py          # Interactive usage examples
├── test_data.py             # Data verification script
├── requirements.txt         # Python dependencies
├── README.md               # Detailed documentation
├── QUICK_START.md          # This file
└── 1.archive/              # Data directory
    ├── orders.csv
    ├── accounts.csv
    ├── sales_reps.csv
    ├── region.csv
    └── web_events.csv
```

## ⚠️ Troubleshooting

### Issue: ModuleNotFoundError
**Solution**: Install missing dependencies
```bash
pip install -r requirements.txt
```

### Issue: Prophet installation fails
**Solution**: Use conda
```bash
conda install -c conda-forge prophet
```

### Issue: TensorFlow/Keras not found
**Solution**: Install TensorFlow
```bash
pip install tensorflow
```

### Issue: Memory error with LSTM
**Solution**: Reduce batch size or epochs
```python
model.train_lstm(epochs=20, batch_size=16)
```

## 📞 Support

For issues or questions:
1. Check the README.md for detailed documentation
2. Review the example_usage.py for code examples
3. Run test_data.py to verify data files

## 🎓 Next Steps

1. **Experiment with different models** - Try each model to see which works best
2. **Tune hyperparameters** - Adjust model parameters for better performance
3. **Add more features** - Engineer additional features from the data
4. **Deploy the model** - Create an API or web interface
5. **Monitor performance** - Track predictions vs actual sales

## 📊 Performance Tips

- **Start with XGBoost** - Usually gives best results
- **Use Random Forest** - For feature importance analysis
- **Try Prophet** - If you need pure time series forecasting
- **Use LSTM** - For complex temporal patterns
- **Compare all models** - Different models work better for different patterns

---

**Happy Predicting! 🚀**
