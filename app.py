"""
Sales Prediction Application with Multiple ML Models
This application uses different datasets to predict sales using various ML models.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

# Time Series Models
try:
    from prophet import Prophet
except ImportError:
    print("Prophet not installed. Install with: pip install prophet")
    Prophet = None

# Deep Learning
try:
    from tensorflow import keras
    from keras.models import Sequential
    from keras.layers import LSTM, Dense, Dropout
    from keras.callbacks import EarlyStopping
except ImportError:
    print("TensorFlow/Keras not installed. Install with: pip install tensorflow")
    keras = None


class SalesPredictionModel:
    """
    A comprehensive sales prediction system with multiple ML models
    Uses Train-Validation-Test split (80%-10%-10%) for proper model evaluation
    """
    
    def __init__(self, data_path='Split Dataset/', use_split_dataset=True):
        """
        Initialize the model with data paths
        
        Args:
            data_path: Path to the Split Dataset folder or original archive
            use_split_dataset: If True, load from Split Dataset folder; if False, load from original archive
        """
        self.data_path = data_path
        self.use_split_dataset = use_split_dataset
        self.models = {}
        self.scaler = StandardScaler()
        self.val_scaler = StandardScaler()  # Separate scaler for validation
        self.label_encoders = {}
        
    def load_data(self):
        """
        Load all datasets from Split Dataset folders (train, val, test)
        or from original archive if use_split_dataset=False
        """
        print("Loading datasets...")
        
        if self.use_split_dataset:
            # Load from Split Dataset folders
            print(f"-> Loading from Split Dataset folders (Train-Val-Test split)...")
            
            # Train sets
            self.orders_train = pd.read_csv(f'{self.data_path}train/orders_train.csv')
            self.accounts_train = pd.read_csv(f'{self.data_path}train/accounts_train.csv')
            self.sales_reps_train = pd.read_csv(f'{self.data_path}train/sales_reps_train.csv')
            self.region_train = pd.read_csv(f'{self.data_path}train/region_train.csv')
            self.web_events_train = pd.read_csv(f'{self.data_path}train/web_events_train.csv')
            
            # Validation sets
            self.orders_val = pd.read_csv(f'{self.data_path}val/orders_val.csv')
            self.accounts_val = pd.read_csv(f'{self.data_path}val/accounts_val.csv')
            self.sales_reps_val = pd.read_csv(f'{self.data_path}val/sales_reps_val.csv')
            self.region_val = pd.read_csv(f'{self.data_path}val/region_val.csv')
            self.web_events_val = pd.read_csv(f'{self.data_path}val/web_events_val.csv')
            
            # Test sets
            self.orders_test = pd.read_csv(f'{self.data_path}test/orders_test.csv')
            self.accounts_test = pd.read_csv(f'{self.data_path}test/accounts_test.csv')
            self.sales_reps_test = pd.read_csv(f'{self.data_path}test/sales_reps_test.csv')
            self.region_test = pd.read_csv(f'{self.data_path}test/region_test.csv')
            self.web_events_test = pd.read_csv(f'{self.data_path}test/web_events_test.csv')
            
            print(f"OK Train - Orders: {self.orders_train.shape}, Accounts: {self.accounts_train.shape}")
            print(f"OK Val   - Orders: {self.orders_val.shape}, Accounts: {self.accounts_val.shape}")
            print(f"OK Test  - Orders: {self.orders_test.shape}, Accounts: {self.accounts_test.shape}")
        else:
            # Load from original archive (fallback)
            print(f"-> Loading from original archive ({self.data_path})...")
            self.orders = pd.read_csv(f'{self.data_path}orders.csv')
            self.accounts = pd.read_csv(f'{self.data_path}accounts.csv')
            self.sales_reps = pd.read_csv(f'{self.data_path}sales_reps.csv')
            self.region = pd.read_csv(f'{self.data_path}region.csv')
            self.web_events = pd.read_csv(f'{self.data_path}web_events.csv')
            
            print(f"Orders: {self.orders.shape}")
            print(f"Accounts: {self.accounts.shape}")
            print(f"Sales Reps: {self.sales_reps.shape}")
            print(f"Region: {self.region.shape}")
            print(f"Web Events: {self.web_events.shape}")
            
            self.data_split_mode = False
        
        return self
    
    def feature_engineering(self):
        """
        Perform feature engineering on the datasets (handles both split and unsplit data)
        """
        print("\nPerforming feature engineering...")
        
        if self.use_split_dataset:
            # Process train, validation, and test sets separately
            self._feature_engineering_split()
        else:
            # Process full dataset (legacy mode)
            self._feature_engineering_legacy()
        
        return self
    
    def _feature_engineering_split(self):
        """Feature engineering for Split Dataset (train/val/test)"""
        # ===== TRAIN SET =====
        self.orders_train['occurred_at'] = pd.to_datetime(self.orders_train['occurred_at'])
        self.web_events_train['occurred_at'] = pd.to_datetime(self.web_events_train['occurred_at'])
        
        # Extract date features
        for df in [self.orders_train]:
            df['day'] = df['occurred_at'].dt.day
            df['month'] = df['occurred_at'].dt.month
            df['year'] = df['occurred_at'].dt.year
            df['dayofweek'] = df['occurred_at'].dt.dayofweek
            df['quarter'] = df['occurred_at'].dt.quarter
            df['week'] = df['occurred_at'].dt.isocalendar().week
            df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        
        # Aggregate web events for train set
        web_events_agg_train = self.web_events_train.groupby('account_id').agg({
            'id': 'count',
            'channel': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'direct'
        }).rename(columns={'id': 'web_event_count', 'channel': 'primary_channel'})
        
        # Merge train set - use LEFT joins to preserve all orders
        self.merged_data_train = self.orders_train.merge(
            self.accounts_train, left_on='account_id', right_on='id', suffixes=('', '_account'), how='left'
        ).merge(
            self.sales_reps_train, left_on='sales_rep_id', right_on='id', suffixes=('', '_rep'), how='left'
        ).merge(
            self.region_train, left_on='region_id', right_on='id', suffixes=('', '_region'), how='left'
        ).merge(
            web_events_agg_train, left_on='account_id', right_on='account_id', how='left'
        )
        
        self.merged_data_train['web_event_count'] = self.merged_data_train['web_event_count'].fillna(0)
        self.merged_data_train['primary_channel'] = self.merged_data_train['primary_channel'].fillna('direct')
        
        # ===== VALIDATION SET =====
        self.orders_val['occurred_at'] = pd.to_datetime(self.orders_val['occurred_at'])
        self.web_events_val['occurred_at'] = pd.to_datetime(self.web_events_val['occurred_at'])
        
        for df in [self.orders_val]:
            df['day'] = df['occurred_at'].dt.day
            df['month'] = df['occurred_at'].dt.month
            df['year'] = df['occurred_at'].dt.year
            df['dayofweek'] = df['occurred_at'].dt.dayofweek
            df['quarter'] = df['occurred_at'].dt.quarter
            df['week'] = df['occurred_at'].dt.isocalendar().week
            df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        
        web_events_agg_val = self.web_events_val.groupby('account_id').agg({
            'id': 'count',
            'channel': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'direct'
        }).rename(columns={'id': 'web_event_count', 'channel': 'primary_channel'})
        
        self.merged_data_val = self.orders_val.merge(
            self.accounts_val, left_on='account_id', right_on='id', suffixes=('', '_account'), how='left'
        ).merge(
            self.sales_reps_val, left_on='sales_rep_id', right_on='id', suffixes=('', '_rep'), how='left'
        ).merge(
            self.region_val, left_on='region_id', right_on='id', suffixes=('', '_region'), how='left'
        ).merge(
            web_events_agg_val, left_on='account_id', right_on='account_id', how='left'
        )
        
        self.merged_data_val['web_event_count'] = self.merged_data_val['web_event_count'].fillna(0)
        self.merged_data_val['primary_channel'] = self.merged_data_val['primary_channel'].fillna('direct')
        
        # ===== TEST SET =====
        self.orders_test['occurred_at'] = pd.to_datetime(self.orders_test['occurred_at'])
        self.web_events_test['occurred_at'] = pd.to_datetime(self.web_events_test['occurred_at'])
        
        for df in [self.orders_test]:
            df['day'] = df['occurred_at'].dt.day
            df['month'] = df['occurred_at'].dt.month
            df['year'] = df['occurred_at'].dt.year
            df['dayofweek'] = df['occurred_at'].dt.dayofweek
            df['quarter'] = df['occurred_at'].dt.quarter
            df['week'] = df['occurred_at'].dt.isocalendar().week
            df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        
        web_events_agg_test = self.web_events_test.groupby('account_id').agg({
            'id': 'count',
            'channel': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'direct'
        }).rename(columns={'id': 'web_event_count', 'channel': 'primary_channel'})
        
        self.merged_data_test = self.orders_test.merge(
            self.accounts_test, left_on='account_id', right_on='id', suffixes=('', '_account'), how='left'
        ).merge(
            self.sales_reps_test, left_on='sales_rep_id', right_on='id', suffixes=('', '_rep'), how='left'
        ).merge(
            self.region_test, left_on='region_id', right_on='id', suffixes=('', '_region'), how='left'
        ).merge(
            web_events_agg_test, left_on='account_id', right_on='account_id', how='left'
        )
        
        self.merged_data_test['web_event_count'] = self.merged_data_test['web_event_count'].fillna(0)
        self.merged_data_test['primary_channel'] = self.merged_data_test['primary_channel'].fillna('direct')
        
        # Encode categorical variables (fit on train, apply to val/test)
        categorical_cols = ['name_region', 'primary_channel']
        for col in categorical_cols:
            if col in self.merged_data_train.columns:
                le = LabelEncoder()
                self.merged_data_train[f'{col}_encoded'] = le.fit_transform(self.merged_data_train[col].astype(str))
                self.merged_data_val[f'{col}_encoded'] = le.transform(self.merged_data_val[col].astype(str))
                self.merged_data_test[f'{col}_encoded'] = le.transform(self.merged_data_test[col].astype(str))
                self.label_encoders[col] = le
        
        print(f"OK Feature Engineering Complete:")
        print(f"   Train: {self.merged_data_train.shape}")
        print(f"   Val:   {self.merged_data_val.shape}")
        print(f"   Test:  {self.merged_data_test.shape}")
    
    def _feature_engineering_legacy(self):
        """Feature engineering for legacy archive mode"""
        # Convert date columns to datetime
        self.orders['occurred_at'] = pd.to_datetime(self.orders['occurred_at'])
        self.web_events['occurred_at'] = pd.to_datetime(self.web_events['occurred_at'])
        
        # Extract date features from orders
        self.orders['day'] = self.orders['occurred_at'].dt.day
        self.orders['month'] = self.orders['occurred_at'].dt.month
        self.orders['year'] = self.orders['occurred_at'].dt.year
        self.orders['dayofweek'] = self.orders['occurred_at'].dt.dayofweek
        self.orders['quarter'] = self.orders['occurred_at'].dt.quarter
        self.orders['week'] = self.orders['occurred_at'].dt.isocalendar().week
        self.orders['is_weekend'] = self.orders['dayofweek'].isin([5, 6]).astype(int)
        
        # Aggregate web events by account
        web_events_agg = self.web_events.groupby('account_id').agg({
            'id': 'count',
            'channel': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'direct'
        }).rename(columns={'id': 'web_event_count', 'channel': 'primary_channel'})
        
        # Merge all datasets
        self.merged_data = self.orders.merge(
            self.accounts, 
            left_on='account_id', 
            right_on='id', 
            suffixes=('', '_account')
        )
        
        self.merged_data = self.merged_data.merge(
            self.sales_reps,
            left_on='sales_rep_id',
            right_on='id',
            suffixes=('', '_rep')
        )
        
        self.merged_data = self.merged_data.merge(
            self.region,
            left_on='region_id',
            right_on='id',
            suffixes=('', '_region')
        )
        
        self.merged_data = self.merged_data.merge(
            web_events_agg,
            left_on='account_id',
            right_on='account_id',
            how='left'
        )
        
        # Fill missing web event counts
        self.merged_data['web_event_count'] = self.merged_data['web_event_count'].fillna(0)
        self.merged_data['primary_channel'] = self.merged_data['primary_channel'].fillna('direct')
        
        # Encode categorical variables
        categorical_cols = ['name_region', 'primary_channel']
        for col in categorical_cols:
            if col in self.merged_data.columns:
                le = LabelEncoder()
                self.merged_data[f'{col}_encoded'] = le.fit_transform(self.merged_data[col].astype(str))
                self.label_encoders[col] = le
        
        print(f"Merged data shape: {self.merged_data.shape}")
        print(f"Features created: {self.merged_data.columns.tolist()}")
    
    def prepare_features(self, target='total_amt_usd'):
        """
        Prepare features for model training (handles both split and unsplit data)
        
        Args:
            target: Target variable to predict (default: total_amt_usd)
        """
        print(f"\nPreparing features for target: {target}")
        
        # Select features for modeling
        feature_cols = [
            'day', 'month', 'year', 'dayofweek', 'quarter', 'week', 'is_weekend',
            'standard_qty', 'gloss_qty', 'poster_qty', 'total',
            'web_event_count', 'name_region_encoded', 'primary_channel_encoded',
            'lat', 'long'
        ]
        
        if self.use_split_dataset:
            # Prepare train/val/test split
            feature_cols = [col for col in feature_cols if col in self.merged_data_train.columns]
            
            self.X_train = self.merged_data_train[feature_cols].copy().fillna(self.merged_data_train[feature_cols].mean())
            self.X_val = self.merged_data_val[feature_cols].copy().fillna(self.merged_data_train[feature_cols].mean())  # Use train mean
            self.X_test = self.merged_data_test[feature_cols].copy().fillna(self.merged_data_train[feature_cols].mean())  # Use train mean
            
            self.y_train = self.merged_data_train[target].copy()
            self.y_val = self.merged_data_val[target].copy()
            self.y_test = self.merged_data_test[target].copy()
            
            print(f"OK Features prepared (Train-Val-Test Split):")
            print(f"   Train: {self.X_train.shape}")
            print(f"   Val:   {self.X_val.shape}")
            print(f"   Test:  {self.X_test.shape}")
            print(f"   Features: {feature_cols}")
        else:
            # Legacy mode - prepare full dataset
            feature_cols = [col for col in feature_cols if col in self.merged_data.columns]
            
            self.X = self.merged_data[feature_cols].copy()
            self.y = self.merged_data[target].copy()
            
            # Handle missing values
            self.X = self.X.fillna(self.X.mean())
            
            print(f"Features shape: {self.X.shape}")
            print(f"Target shape: {self.y.shape}")
            print(f"Selected features: {feature_cols}")
        
        return self
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets (legacy mode only)
        For Split Dataset mode, data is already split, so this just scales it.
        """
        if self.use_split_dataset:
            # Data is already split - just scale them
            print("\n- Scaling pre-split data...")
            
            # Scale using training set statistics
            self.X_train_scaled = self.scaler.fit_transform(self.X_train)
            self.X_val_scaled = self.scaler.transform(self.X_val)
            self.X_test_scaled = self.scaler.transform(self.X_test)
            
            print(f"OK Data Scaling Complete:")
            print(f"   Train: {self.X_train_scaled.shape}")
            print(f"   Val:   {self.X_val_scaled.shape}")
            print(f"   Test:  {self.X_test_scaled.shape}")
        else:
            # Legacy mode - split the data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state
            )
            
            # Scale features
            self.X_train_scaled = self.scaler.fit_transform(self.X_train)
            self.X_test_scaled = self.scaler.transform(self.X_test)
            
            print(f"\nTrain set: {self.X_train.shape}")
            print(f"Test set: {self.X_test.shape}")
        
        return self
    
    def train_linear_regression(self):
        """
        Train Linear Regression model with validation set
        """
        print("\n" + "="*60)
        print("Training Linear Regression Model")
        print("="*60)
        
        model = LinearRegression()
        
        if self.use_split_dataset:
            # Train on training set, validate on validation set, test on test set
            model.fit(self.X_train_scaled, self.y_train)
            
            # Predictions
            y_pred_train = model.predict(self.X_train_scaled)
            y_pred_val = model.predict(self.X_val_scaled)
            y_pred_test = model.predict(self.X_test_scaled)
            
            # Metrics for all three sets
            train_r2 = r2_score(self.y_train, y_pred_train)
            val_r2 = r2_score(self.y_val, y_pred_val)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(self.y_val, y_pred_val))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            val_mae = mean_absolute_error(self.y_val, y_pred_val)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            self.models['Linear Regression'] = {
                'model': model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'val_mae': val_mae,
                'test_mae': test_mae
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Val R²:   {val_r2:.4f}")
            print(f"Test R²:  {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Val RMSE:   ${val_rmse:.2f}")
            print(f"Test RMSE:  ${test_rmse:.2f}")
            print(f"Val MAE:    ${val_mae:.2f}")
            print(f"Test MAE:   ${test_mae:.2f}")
        else:
            # Legacy mode - train/test only
            model.fit(self.X_train_scaled, self.y_train)
            
            y_pred_train = model.predict(self.X_train_scaled)
            y_pred_test = model.predict(self.X_test_scaled)
            
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            self.models['Linear Regression'] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Test MAE: ${test_mae:.2f}")
        
        return self
    
    def train_random_forest(self, n_estimators=100, max_depth=10, random_state=42):
        """
        Train Random Forest model with validation set for hyperparameter tuning
        """
        print("\n" + "="*60)
        print("Training Random Forest Model")
        print("="*60)
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        
        if self.use_split_dataset:
            model.fit(self.X_train, self.y_train)
            
            # Predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_val = model.predict(self.X_val)
            y_pred_test = model.predict(self.X_test)
            
            # Metrics
            train_r2 = r2_score(self.y_train, y_pred_train)
            val_r2 = r2_score(self.y_val, y_pred_val)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(self.y_val, y_pred_val))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            val_mae = mean_absolute_error(self.y_val, y_pred_val)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.models['Random Forest'] = {
                'model': model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'val_mae': val_mae,
                'test_mae': test_mae,
                'feature_importance': feature_importance
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Val R²:   {val_r2:.4f}")
            print(f"Test R²:  {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Val RMSE:   ${val_rmse:.2f}")
            print(f"Test RMSE:  ${test_rmse:.2f}")
            print(f"Val MAE:    ${val_mae:.2f}")
            print(f"Test MAE:   ${test_mae:.2f}")
        else:
            model.fit(self.X_train, self.y_train)
            
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            feature_importance = pd.DataFrame({
                'feature': self.X.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.models['Random Forest'] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'feature_importance': feature_importance
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Test MAE: ${test_mae:.2f}")
        
        print("\nTop 5 Important Features:")
        print(feature_importance.head())
        
        return self
    
    def train_xgboost(self, n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42):
        """
        Train XGBoost model with validation set
        """
        print("\n" + "="*60)
        print("Training XGBoost Model")
        print("="*60)
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1
        )
        
        if self.use_split_dataset:
            model.fit(self.X_train, self.y_train)
            
            # Predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_val = model.predict(self.X_val)
            y_pred_test = model.predict(self.X_test)
            
            # Metrics
            train_r2 = r2_score(self.y_train, y_pred_train)
            val_r2 = r2_score(self.y_val, y_pred_val)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(self.y_val, y_pred_val))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            val_mae = mean_absolute_error(self.y_val, y_pred_val)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.models['XGBoost'] = {
                'model': model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'val_mae': val_mae,
                'test_mae': test_mae,
                'feature_importance': feature_importance
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Val R²:   {val_r2:.4f}")
            print(f"Test R²:  {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Val RMSE:   ${val_rmse:.2f}")
            print(f"Test RMSE:  ${test_rmse:.2f}")
            print(f"Val MAE:    ${val_mae:.2f}")
            print(f"Test MAE:   ${test_mae:.2f}")
        else:
            model.fit(self.X_train, self.y_train)
            
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            feature_importance = pd.DataFrame({
                'feature': self.X.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.models['XGBoost'] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'feature_importance': feature_importance
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Test MAE: ${test_mae:.2f}")
        
        print("\nTop 5 Important Features:")
        print(feature_importance.head())
        
        return self
    
    def train_gradient_boosting(self, n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42):
        """
        Train Gradient Boosting model with validation set
        """
        print("\n" + "="*60)
        print("Training Gradient Boosting Model")
        print("="*60)
        
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state
        )
        
        if self.use_split_dataset:
            model.fit(self.X_train, self.y_train)
            
            # Predictions
            y_pred_train = model.predict(self.X_train)
            y_pred_val = model.predict(self.X_val)
            y_pred_test = model.predict(self.X_test)
            
            # Metrics
            train_r2 = r2_score(self.y_train, y_pred_train)
            val_r2 = r2_score(self.y_val, y_pred_val)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(self.y_val, y_pred_val))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            val_mae = mean_absolute_error(self.y_val, y_pred_val)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            # Feature importance
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.models['Gradient Boosting'] = {
                'model': model,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'val_mae': val_mae,
                'test_mae': test_mae,
                'feature_importance': feature_importance
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Val R²:   {val_r2:.4f}")
            print(f"Test R²:  {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Val RMSE:   ${val_rmse:.2f}")
            print(f"Test RMSE:  ${test_rmse:.2f}")
            print(f"Val MAE:    ${val_mae:.2f}")
            print(f"Test MAE:   ${test_mae:.2f}")
        else:
            model.fit(self.X_train, self.y_train)
            
            y_pred_train = model.predict(self.X_train)
            y_pred_test = model.predict(self.X_test)
            
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            
            feature_importance = pd.DataFrame({
                'feature': self.X.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            self.models['Gradient Boosting'] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'feature_importance': feature_importance
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Test MAE: ${test_mae:.2f}")
        
        print("\nTop 5 Important Features:")
        print(feature_importance.head())
        
        return self
    
    def train_prophet(self):
        """
        Train Prophet model for time series forecasting with validation
        """
        if Prophet is None:
            print("\nProphet not available. Skipping...")
            return self
        
        print("\n" + "="*60)
        print("Training Prophet Model (Time Series)")
        print("="*60)
        
        if self.use_split_dataset:
            # Use pre-split time series data
            prophet_train = self.merged_data_train[['occurred_at', 'total_amt_usd']].copy()
            prophet_train.columns = ['ds', 'y']
            prophet_train = prophet_train.sort_values('ds')
            
            prophet_val = self.merged_data_val[['occurred_at', 'total_amt_usd']].copy()
            prophet_val.columns = ['ds', 'y']
            prophet_val = prophet_val.sort_values('ds')
            
            prophet_test = self.merged_data_test[['occurred_at', 'total_amt_usd']].copy()
            prophet_test.columns = ['ds', 'y']
            prophet_test = prophet_test.sort_values('ds')
            
            # Train on training set
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False
            )
            model.fit(prophet_train)
            
            # Make predictions for validation and test
            future_val = model.make_future_dataframe(periods=len(prophet_val), freq='D')
            forecast_val = model.predict(future_val)
            val_pred = forecast_val.iloc[len(prophet_train):len(prophet_train)+len(prophet_val)]['yhat'].values
            
            future_test = model.make_future_dataframe(periods=len(prophet_val)+len(prophet_test), freq='D')
            forecast_test = model.predict(future_test)
            test_pred = forecast_test.iloc[len(prophet_train)+len(prophet_val):]['yhat'].values
            
            val_actual = prophet_val['y'].values
            test_actual = prophet_test['y'].values
            
            # Metrics
            val_r2 = r2_score(val_actual, val_pred)
            test_r2 = r2_score(test_actual, test_pred)
            val_rmse = np.sqrt(mean_squared_error(val_actual, val_pred))
            test_rmse = np.sqrt(mean_squared_error(test_actual, test_pred))
            val_mae = mean_absolute_error(val_actual, val_pred)
            test_mae = mean_absolute_error(test_actual, test_pred)
            
            self.models['Prophet'] = {
                'model': model,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'val_mae': val_mae,
                'test_mae': test_mae,
                'forecast': forecast_test
            }
            
            print(f"Val R²:  {val_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Val RMSE:  ${val_rmse:.2f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Val MAE:   ${val_mae:.2f}")
            print(f"Test MAE:  ${test_mae:.2f}")
        else:
            # Legacy mode
            prophet_data = self.merged_data[['occurred_at', 'total_amt_usd']].copy()
            prophet_data.columns = ['ds', 'y']
            prophet_data = prophet_data.sort_values('ds')
            
            # Split data
            train_size = int(len(prophet_data) * 0.8)
            train_prophet = prophet_data[:train_size]
            test_prophet = prophet_data[train_size:]
            
            # Train model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False
            )
            model.fit(train_prophet)
            
            # Make predictions
            future = model.make_future_dataframe(periods=len(test_prophet))
            forecast = model.predict(future)
            
            # Get test predictions
            test_pred = forecast.iloc[train_size:]['yhat'].values
            test_actual = test_prophet['y'].values
            
            # Metrics
            test_r2 = r2_score(test_actual, test_pred)
            test_rmse = np.sqrt(mean_squared_error(test_actual, test_pred))
            test_mae = mean_absolute_error(test_actual, test_pred)
            
            self.models['Prophet'] = {
                'model': model,
                'test_r2': test_r2,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'forecast': forecast
            }
            
            print(f"Test R²: {test_r2:.4f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Test MAE: ${test_mae:.2f}")
        
        return self
    
    def train_lstm(self, epochs=50, batch_size=32, lookback=30):
        """
        Train LSTM model for time series prediction with validation set
        """
        if keras is None:
            print("\nTensorFlow/Keras not available. Skipping LSTM...")
            return self
        
        print("\n" + "="*60)
        print("Training LSTM Model (Deep Learning)")
        print("="*60)
        
        if self.use_split_dataset:
            # Prepare time series data from splits
            ts_data_train = self.merged_data_train[['occurred_at', 'total_amt_usd']].copy()
            ts_data_train = ts_data_train.sort_values('occurred_at')
            
            ts_data_val = self.merged_data_val[['occurred_at', 'total_amt_usd']].copy()
            ts_data_val = ts_data_val.sort_values('occurred_at')
            
            ts_data_test = self.merged_data_test[['occurred_at', 'total_amt_usd']].copy()
            ts_data_test = ts_data_test.sort_values('occurred_at')
            
            # Combine for scaling (fit on train data)
            all_values = np.concatenate([
                ts_data_train['total_amt_usd'].values,
                ts_data_val['total_amt_usd'].values,
                ts_data_test['total_amt_usd'].values
            ]).reshape(-1, 1)
            
            lstm_scaler = StandardScaler()
            lstm_scaler.fit(ts_data_train['total_amt_usd'].values.reshape(-1, 1))
            
            scaled_train = lstm_scaler.transform(ts_data_train['total_amt_usd'].values.reshape(-1, 1))
            scaled_val = lstm_scaler.transform(ts_data_val['total_amt_usd'].values.reshape(-1, 1))
            scaled_test = lstm_scaler.transform(ts_data_test['total_amt_usd'].values.reshape(-1, 1))
            
            # Create sequences
            def create_sequences(data, lookback):
                X, y = [], []
                for i in range(len(data) - lookback):
                    X.append(data[i:i+lookback])
                    y.append(data[i+lookback])
                return np.array(X), np.array(y)
            
            X_train_lstm, y_train_lstm = create_sequences(scaled_train, lookback)
            X_val_lstm, y_val_lstm = create_sequences(scaled_val, lookback)
            X_test_lstm, y_test_lstm = create_sequences(scaled_test, lookback)
            
            # Build LSTM model
            model = Sequential([
                LSTM(50, activation='relu', return_sequences=True, input_shape=(lookback, 1)),
                Dropout(0.2),
                LSTM(50, activation='relu'),
                Dropout(0.2),
                Dense(1)
            ])
            
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            # Train model with validation set for monitoring
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            history = model.fit(
                X_train_lstm, y_train_lstm,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val_lstm, y_val_lstm),
                callbacks=[early_stop],
                verbose=0
            )
            
            # Predictions
            y_pred_train = model.predict(X_train_lstm, verbose=0)
            y_pred_val = model.predict(X_val_lstm, verbose=0)
            y_pred_test = model.predict(X_test_lstm, verbose=0)
            
            # Inverse transform
            y_train_actual = lstm_scaler.inverse_transform(y_train_lstm)
            y_val_actual = lstm_scaler.inverse_transform(y_val_lstm)
            y_test_actual = lstm_scaler.inverse_transform(y_test_lstm)
            y_pred_train_actual = lstm_scaler.inverse_transform(y_pred_train)
            y_pred_val_actual = lstm_scaler.inverse_transform(y_pred_val)
            y_pred_test_actual = lstm_scaler.inverse_transform(y_pred_test)
            
            # Metrics
            train_r2 = r2_score(y_train_actual, y_pred_train_actual)
            val_r2 = r2_score(y_val_actual, y_pred_val_actual)
            test_r2 = r2_score(y_test_actual, y_pred_test_actual)
            train_rmse = np.sqrt(mean_squared_error(y_train_actual, y_pred_train_actual))
            val_rmse = np.sqrt(mean_squared_error(y_val_actual, y_pred_val_actual))
            test_rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_test_actual))
            val_mae = mean_absolute_error(y_val_actual, y_pred_val_actual)
            test_mae = mean_absolute_error(y_test_actual, y_pred_test_actual)
            
            self.models['LSTM'] = {
                'model': model,
                'scaler': lstm_scaler,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'test_rmse': test_rmse,
                'val_mae': val_mae,
                'test_mae': test_mae,
                'history': history.history
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Val R²:   {val_r2:.4f}")
            print(f"Test R²:  {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Val RMSE:   ${val_rmse:.2f}")
            print(f"Test RMSE:  ${test_rmse:.2f}")
            print(f"Val MAE:    ${val_mae:.2f}")
            print(f"Test MAE:   ${test_mae:.2f}")
        else:
            # Legacy mode
            ts_data = self.merged_data[['occurred_at', 'total_amt_usd']].copy()
            ts_data = ts_data.sort_values('occurred_at')
            values = ts_data['total_amt_usd'].values.reshape(-1, 1)
            
            lstm_scaler = StandardScaler()
            scaled_values = lstm_scaler.fit_transform(values)
            
            def create_sequences(data, lookback):
                X, y = [], []
                for i in range(len(data) - lookback):
                    X.append(data[i:i+lookback])
                    y.append(data[i+lookback])
                return np.array(X), np.array(y)
            
            X_lstm, y_lstm = create_sequences(scaled_values, lookback)
            
            # Split data
            train_size = int(len(X_lstm) * 0.8)
            X_train_lstm = X_lstm[:train_size]
            X_test_lstm = X_lstm[train_size:]
            y_train_lstm = y_lstm[:train_size]
            y_test_lstm = y_lstm[train_size:]
            
            # Build LSTM model
            model = Sequential([
                LSTM(50, activation='relu', return_sequences=True, input_shape=(lookback, 1)),
                Dropout(0.2),
                LSTM(50, activation='relu'),
                Dropout(0.2),
                Dense(1)
            ])
            
            model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            history = model.fit(
                X_train_lstm, y_train_lstm,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                callbacks=[early_stop],
                verbose=0
            )
            
            # Predictions
            y_pred_train = model.predict(X_train_lstm, verbose=0)
            y_pred_test = model.predict(X_test_lstm, verbose=0)
            
            # Inverse transform
            y_train_actual = lstm_scaler.inverse_transform(y_train_lstm)
            y_test_actual = lstm_scaler.inverse_transform(y_test_lstm)
            y_pred_train_actual = lstm_scaler.inverse_transform(y_pred_train)
            y_pred_test_actual = lstm_scaler.inverse_transform(y_pred_test)
            
            # Metrics
            train_r2 = r2_score(y_train_actual, y_pred_train_actual)
            test_r2 = r2_score(y_test_actual, y_pred_test_actual)
            train_rmse = np.sqrt(mean_squared_error(y_train_actual, y_pred_train_actual))
            test_rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_test_actual))
            test_mae = mean_absolute_error(y_test_actual, y_pred_test_actual)
            
            self.models['LSTM'] = {
                'model': model,
                'scaler': lstm_scaler,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'history': history.history
            }
            
            print(f"Train R²: {train_r2:.4f}")
            print(f"Test R²: {test_r2:.4f}")
            print(f"Train RMSE: ${train_rmse:.2f}")
            print(f"Test RMSE: ${test_rmse:.2f}")
            print(f"Test MAE: ${test_mae:.2f}")
        
        return self
    
    def compare_models(self):
        """
        Compare all trained models with Train-Validation-Test metrics
        """
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        
        if self.use_split_dataset:
            # Show Train-Val-Test comparison
            comparison = []
            for name, model_info in self.models.items():
                comparison.append({
                    'Model': name,
                    'Train R²': f"{model_info.get('train_r2', 'N/A'):.4f}" if isinstance(model_info.get('train_r2'), float) else 'N/A',
                    'Val R²': f"{model_info.get('val_r2', 'N/A'):.4f}" if isinstance(model_info.get('val_r2'), float) else 'N/A',
                    'Test R²': f"{model_info.get('test_r2', 'N/A'):.4f}" if isinstance(model_info.get('test_r2'), float) else 'N/A',
                    'Test RMSE': f"${model_info.get('test_rmse', 'N/A'):.2f}" if isinstance(model_info.get('test_rmse'), float) else 'N/A'
                })
            
            comparison_df = pd.DataFrame(comparison)
            print("\n" + comparison_df.to_string(index=False))
            
            print("\n" + "="*80)
            print("📊 DETAILED METRICS BY MODEL:")
            print("="*80)
            for name, model_info in self.models.items():
                print(f"\n{name}:")
                print(f"  Train R²:  {model_info.get('train_r2', 'N/A')}")
                print(f"  Val R²:    {model_info.get('val_r2', 'N/A')}")
                print(f"  Test R²:   {model_info.get('test_r2', 'N/A')}")
                if model_info.get('train_rmse') is not None:
                    print(f"  Train RMSE: ${model_info.get('train_rmse', 'N/A'):.2f}")
                print(f"  Val RMSE:  ${model_info.get('val_rmse', 'N/A'):.2f}")
                print(f"  Test RMSE: ${model_info.get('test_rmse', 'N/A'):.2f}")
                print(f"  Val MAE:   ${model_info.get('val_mae', 'N/A'):.2f}")
                print(f"  Test MAE:  ${model_info.get('test_mae', 'N/A'):.2f}")
            
            # Find best model based on test R²
            test_r2_scores = {}
            for name, model_info in self.models.items():
                if isinstance(model_info.get('test_r2'), float):
                    test_r2_scores[name] = model_info.get('test_r2')
            
            if test_r2_scores:
                best_model = max(test_r2_scores, key=test_r2_scores.get)
                print("\n" + "="*80)
                print(f"🏆 BEST MODEL (by Test R²): {best_model} (R² = {test_r2_scores[best_model]:.4f})")
                print("="*80)
        else:
            # Legacy comparison (train/test only)
            comparison = []
            for name, model_info in self.models.items():
                comparison.append({
                    'Model': name,
                    'Test R²': model_info.get('test_r2', 'N/A'),
                    'Test RMSE': model_info.get('test_rmse', 'N/A'),
                    'Test MAE': model_info.get('test_mae', 'N/A')
                })
            
            comparison_df = pd.DataFrame(comparison)
            print(comparison_df.to_string(index=False))
            
            # Find best model
            if len(comparison_df) > 0:
                best_model_idx = comparison_df['Test R²'].astype(float).idxmax()
                best_model = comparison_df.loc[best_model_idx, 'Model']
                print(f"\n🏆 Best Model: {best_model}")
        
        return comparison_df
    
    def predict(self, model_name, X_new):
        """
        Make predictions using a specific model
        
        Args:
            model_name: Name of the model to use
            X_new: New data for prediction
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(self.models.keys())}")
        
        model_info = self.models[model_name]
        model = model_info['model']
        
        if model_name == 'Linear Regression':
            X_new_scaled = self.scaler.transform(X_new)
            predictions = model.predict(X_new_scaled)
        elif model_name in ['Random Forest', 'XGBoost', 'Gradient Boosting']:
            predictions = model.predict(X_new)
        else:
            raise NotImplementedError(f"Prediction not implemented for {model_name}")
        
        return predictions


def main():
    """
    Main function to demonstrate the sales prediction system
    """
    print("="*60)
    print("SALES PREDICTION SYSTEM")
    print("="*60)
    
    # Initialize model
    sales_model = SalesPredictionModel()
    
    # Load and prepare data
    sales_model.load_data()
    sales_model.feature_engineering()
    sales_model.prepare_features(target='total_amt_usd')
    sales_model.split_data()
    
    # Train all models
    sales_model.train_linear_regression()
    sales_model.train_random_forest()
    sales_model.train_xgboost()
    sales_model.train_gradient_boosting()
    sales_model.train_prophet()
    sales_model.train_lstm()
    
    # Compare models
    comparison = sales_model.compare_models()
    
    print("\n" + "="*60)
    print("Training Complete! All models are ready for predictions.")
    print("="*60)
    
    return sales_model, comparison


if __name__ == "__main__":
    model, comparison = main()
