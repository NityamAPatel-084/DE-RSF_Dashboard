# Phase 2: Dashboard Enhancements and Visualization Upgrade

## Overview of Changes
During Phase 2, we addressed several runtime and structural issues within the Streamlit application to ensure a flawless presentation for the project viva. 

1. **Resolution of Execution Errors:** Fixed a major bug involving Python environment package availability (`xgboost`) and Streamlit terminal encoding errors caused by console emojis which were resulting in silent crashes.
2. **Creation of `streamlit_dashboard_v3.py`:** 
   - We preserved the highly successful and visually appealing layout from `v2`, which contained detailed metrics, dynamic health gauges, and specific conditional formatting (e.g., highlighting "Data Leakage" for Linear Regression).
   - We merged this with a brand new, data-driven **Comprehensive Analysis** view that directly reads the dataset (`orders.csv`) independent of the machine learning pipeline to guarantee zero-crash execution.

## The Comprehensive Analysis Section
A new section was added to combine the best aspects of Exploratory Data Analysis (EDA) and Model Evaluation into a single cohesive view. Below are the 6 critical graphs included in this section and the detailed rationale behind why they were chosen for the final presentation.

### 1. Correlation Heatmap
**Why we included it:** 
The correlation heatmap acts as the foundational step of our analysis. It visually highlights the positive and negative relationships between numerical features and our target variable (`total_amt_usd`). This graph is crucial for a viva presentation because it instantly justifies our feature selection. It proves to the examiner that we understand multicollinearity (how features relate to each other) and shows exactly which product quantities (standard, gloss, or poster) drive the most revenue.

### 2. Monthly Sales (Time-Series Trend)
**Why we included it:** 
Even though our best-performing models (Gradient Boosting, Random Forest) are tree-based rather than time-series-based, the business context of retail sales forecasting inherently revolves around time. The Monthly Sales line chart demonstrates the overall revenue trajectory and helps identify potential seasonality or anomalies. This provides essential business intelligence context before diving into the complex machine learning metrics.

### 3. Feature Importance (Winner Model)
**Why we included it:** 
Machine learning models are often criticized for being "black boxes." The Feature Importance bar chart directly combats this by breaking down exactly how the Gradient Boosting model is making its decisions. By showing that specific features heavily influence the prediction outcome, we provide transparency and explainability, which is a major scoring point in any data science evaluation.

### 4. Model Comparison (R² Scores)
**Why we included it:** 
We trained 5 different models (Gradient Boosting, Random Forest, XGBoost, Linear Regression, and Prophet). The Model Comparison chart visually plots their Test R² scores side-by-side. This instantly justifies our decision to choose Gradient Boosting as the champion model. It saves time during the presentation by visually communicating the leaderboard rather than forcing the audience to read through tables of raw numbers.

### 5. Actual vs Predicted (Test Set)
**Why we included it:** 
R² and MAE scores are just abstract numbers. The Actual vs Predicted scatter plot provides a tangible, visual representation of the model's accuracy. By plotting the model's predictions against a "perfect" diagonal line, the audience can immediately see where the model excels and where it struggles (for example, if it under-predicts extremely large sales). It is the ultimate visual proof that the model actually works on unseen test data.

### 6. Error Distribution (Residuals)
**Why we included it:** 
The Error Distribution histogram analyzes the residuals (the difference between actual and predicted values). A healthy model should have errors normally distributed around zero. Including this chart proves that we conducted a rigorous mathematical evaluation of the model's behavior, ensuring there is no systematic bias in our predictions. It answers the critical question: *"When the model is wrong, how wrong is it usually?"*
