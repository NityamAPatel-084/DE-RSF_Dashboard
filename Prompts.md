"""This are different datasets .
I want to create a Machine learning Model
Ensure Feature Engineering.
Also give option to the user for choosing different ML models by which user can predict the target value. Models are mentioned below :
✅ Linear Regression
✅ Random Forest
✅ XGBoost / Gradient Boosting
✅ Prophet (for time series)
✅ LSTM (advanced)

For now just Create the Models in the app.py."""




This are different datasets .
I am building a project in which using different datasets I can predict Sales .

web_events.csv
sales_reps.csv
region.csv
orders.csv
accounts.csv
 

Ensure Feature Engineering like :
df['date'] = pd.to_datetime(df['date'])
df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['dayofweek'] = df['date'].dt.dayofweek
.

Also give option to the user for choosing different ML models by which user can predict the target value. Models are mentioned below :
✅ Linear Regression
✅ Random Forest
✅ XGBoost / Gradient Boosting
✅ Prophet (for time series)
✅ LSTM (advanced)

For now just Create the Models in the app.py.
app.py
 

I want to ask few things :
Are all the models created ? 
Are the datasets splitted according to the training and testing ?