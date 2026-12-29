# Retail Sales Forecasting - Project Baghavad Geeta (Context.md) v1.0

> Master Knowledge Base for the Retail Sales Forecasting Project

## 1. Project Identity
- **Title:** Retail Sales Forecasting using Machine Learning
- **Project Type:** Final Year Engineering Project
- **Goal:** Forecast retail sales using ML models and present insights through an interactive dashboard.

## 2. Current Project Status
Completed:
- Dataset collection
- Data cleaning & preprocessing
- Feature engineering
- Exploratory Data Analysis
- Model training
- Train/Validation/Test evaluation
- Dashboard development

Planned (Future):
- Firebase Authentication
- Login/Registration
- HTML/CSS Frontend
- Cloud deployment

## 3. Dataset
Datasets merged:
- orders.csv
- accounts.csv
- sales_reps.csv
- region.csv
- web_events.csv

Split:
- Train 80%
- Validation 10%
- Test 10%

Orders:
- Train: 3240
- Validation: 405
- Test: 405

## 4. ML Pipeline
Raw Data
→ Cleaning
→ Feature Engineering
→ EDA
→ Train/Validation/Test
→ Model Training
→ Evaluation
→ Dashboard

## 5. Models
- Linear Regression
- Random Forest
- XGBoost
- Gradient Boosting
- Prophet
- LSTM (planned)

## 6. Results

### Winner
Gradient Boosting

Metrics
- Test R²: 0.6979
- Validation R²: 0.9474
- RMSE: 8219.28
- MAE: 610.83

### Other Models
Random Forest:
- Strong backup model

XGBoost:
- Severe overfitting

Linear Regression:
- Perfect score due to data leakage

Prophet:
- Unsuitable for this dataset

## 7. Dashboard
Includes:
- Model Leaderboard
- Train/Val/Test Comparison
- Error Metrics
- Correlation Heatmap
- Monthly Sales Trend
- Feature Importance
- Actual vs Predicted
- Error Distribution
- Dataset Statistics
- Key Insights

## 8. Key Engineering Decisions
- Introduced Validation dataset to detect overfitting.
- Chose Gradient Boosting because it balanced learning and generalization.
- Excluded Linear Regression due to data leakage.
- Excluded Prophet because temporal assumptions were violated.

## 9. Challenges
- Dataset merging
- Feature engineering
- Overfitting detection
- Streamlit visualization issues
- XGBoost environment issues

## 10. Technologies
Python
Pandas
NumPy
Scikit-Learn
XGBoost
Prophet
Matplotlib
Plotly
Streamlit

## 11. Development Journey
Problem Selection
→ Dataset Collection
→ Cleaning
→ Feature Engineering
→ EDA
→ Model Training
→ Validation
→ Dashboard
→ Documentation
→ PPT

## 12. Viva Notes
- Explain why Train/Validation/Test was used.
- Explain why Gradient Boosting won.
- Explain why XGBoost overfit.
- Explain why Linear Regression was rejected.
- Explain dashboard insights.

## 13. Future Scope
- Authentication
- Frontend
- Cloud deployment
- Real-time prediction
- Automated retraining
- APIs

## 14. Single Source of Truth
This document serves as the foundation for:
- PPT
- Report
- Viva
- GitHub README
- Resume
- Documentation

Version: 1.0
