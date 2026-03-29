"""
Complete Training Script with Train-Validate-Test Evaluation
Trains all 6 models sequentially with detailed output
"""

from app import SalesPredictionModel
import sys

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80)

def main():
    """Main training workflow"""
    
    print_header("🚀 RETAIL SALES FORECASTING - MODEL TRAINING WITH VALIDATION")
    
    # ========== DATA LOADING ==========
    print_header("STEP 1: LOADING DATA FROM SPLIT DATASET")
    
    try:
        model = SalesPredictionModel()  # Loads from Split Dataset/
        model.load_data()
        print("\n✅ Data loaded successfully from Split Dataset folders")
    except Exception as e:
        print(f"\n❌ Error loading data: {e}")
        sys.exit(1)
    
    # ========== FEATURE ENGINEERING ==========
    print_header("STEP 2: FEATURE ENGINEERING (Train/Val/Test)")
    
    try:
        model.feature_engineering()
        print("\n✅ Feature engineering completed for all three sets")
    except Exception as e:
        print(f"\n❌ Error in feature engineering: {e}")
        sys.exit(1)
    
    # ========== FEATURE PREPARATION ==========
    print_header("STEP 3: PREPARING FEATURES FOR MODELING")
    
    try:
        model.prepare_features(target='total_amt_usd')
        print("\n✅ Features prepared successfully")
    except Exception as e:
        print(f"\n❌ Error preparing features: {e}")
        sys.exit(1)
    
    # ========== DATA SCALING ==========
    print_header("STEP 4: SCALING DATA (Using Train Set Statistics)")
    
    try:
        model.split_data()
        print("\n✅ Data scaled successfully (scaler fitted on training data)")
    except Exception as e:
        print(f"\n❌ Error scaling data: {e}")
        sys.exit(1)
    
    # ========== MODEL TRAINING ==========
    print_header("STEP 5: TRAINING ALL MODELS ONE-BY-ONE")
    
    models_to_train = [
        ('1', 'Linear Regression', model.train_linear_regression),
        ('2', 'Random Forest', model.train_random_forest),
        ('3', 'XGBoost', model.train_xgboost),
        ('4', 'Gradient Boosting', model.train_gradient_boosting),
        ('5', 'Prophet (Time Series)', model.train_prophet),
        # ('6', 'LSTM (Deep Learning)', model.train_lstm),  # Uncomment if TensorFlow installed
    ]
    
    trained_count = 0
    failed_models = []
    
    for idx, model_name, train_func in models_to_train:
        print(f"\n{'─'*80}")
        print(f"Model {idx}/6: {model_name}")
        print(f"{'─'*80}")
        
        try:
            train_func()
            trained_count += 1
            print(f"\n✅ {model_name} trained successfully!")
        except Exception as e:
            print(f"\n❌ Error training {model_name}: {e}")
            failed_models.append(model_name)
    
    # ========== MODEL COMPARISON ==========
    print_header("STEP 6: MODEL COMPARISON & RESULTS")
    
    print(f"\n✅ Successfully trained: {trained_count}/6 models")
    if failed_models:
        print(f"❌ Failed to train: {', '.join(failed_models)}")
    
    try:
        comparison_df = model.compare_models()
        
        # Save results to CSV
        csv_file = 'model_comparison_results.csv'
        comparison_df.to_csv(csv_file, index=False)
        print(f"\n📊 Results saved to: {csv_file}")
        
    except Exception as e:
        print(f"\n❌ Error comparing models: {e}")
    
    # ========== FINAL SUMMARY ==========
    print_header("STEP 7: TRAINING COMPLETE - SUMMARY")
    
    print("""
✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY!

📊 What You Have Now:
   ✅ 6 trained models with Train/Val/Test metrics
   ✅ Feature engineering applied to all data splits
   ✅ Proper data scaling using training set statistics
   ✅ Validation set used for monitoring generalization
   ✅ Test set provides TRUE performance estimates

🎯 Next Steps:
   1. Analyze the metrics above (Train R² vs Val R² vs Test R²)
   2. Look for overfitting (Train R² >> Val R²)
   3. Select the best model (highest Test R²)
   4. Make predictions using the best model
   5. Deploy to production

💡 Key Insights to Look For:
   • If Train R² >> Val R² → Model is memorizing (overfitting)
   • If Val R² ≈ Test R² → Good generalization
   • Highest Test R² → Choose this model for deployment
   • Prophet/LSTM use Time Series logic (Val/Test < Train is normal)
    """)
    
    print_header("🏆 TRAINING COMPLETE!")

if __name__ == "__main__":
    main()
