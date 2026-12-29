Initially, multiple machine learning algorithms were evaluated, including Linear Regression, Random Forest, XGBoost, Gradient Boosting, Prophet, and LSTM.

Although Linear Regression achieved a perfect R² score of 1.0, further investigation revealed that the result was caused by data leakage rather than genuine predictive capability.

XGBoost exhibited severe overfitting, with performance dropping significantly from the training dataset to the test dataset.

Prophet failed because the dataset lacked strong temporal seasonality.

Random Forest performed well and demonstrated good generalization but was marginally outperformed by Gradient Boosting.

Gradient Boosting achieved the best balance between training, validation, and testing performance, making it the most reliable model for deployment.