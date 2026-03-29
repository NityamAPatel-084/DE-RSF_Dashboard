"""
Example script demonstrating how to use different ML models
for sales prediction with user choice
"""

from app import SalesPredictionModel


def display_menu():
    """Display model selection menu"""
    print("\n" + "="*60)
    print("SALES PREDICTION - MODEL SELECTION")
    print("="*60)
    print("\nAvailable Models:")
    print("1. Linear Regression")
    print("2. Random Forest")
    print("3. XGBoost")
    print("4. Gradient Boosting")
    print("5. Prophet (Time Series)")
    print("6. LSTM (Deep Learning)")
    print("7. Train All Models")
    print("8. Exit")
    print("="*60)


def train_selected_models(model, choices):
    """Train selected models based on user choices"""
    
    model_mapping = {
        '1': ('Linear Regression', model.train_linear_regression),
        '2': ('Random Forest', model.train_random_forest),
        '3': ('XGBoost', model.train_xgboost),
        '4': ('Gradient Boosting', model.train_gradient_boosting),
        '5': ('Prophet', model.train_prophet),
        '6': ('LSTM', model.train_lstm)
    }
    
    trained_models = []
    
    for choice in choices:
        if choice in model_mapping:
            model_name, train_func = model_mapping[choice]
            print(f"\nTraining {model_name}...")
            train_func()
            trained_models.append(model_name)
    
    return trained_models


def interactive_mode():
    """Run interactive model selection"""
    print("\n🚀 Initializing Sales Prediction System...")
    
    # Initialize and prepare data
    sales_model = SalesPredictionModel()
    sales_model.load_data()
    sales_model.feature_engineering()
    sales_model.prepare_features(target='total_amt_usd')
    sales_model.split_data()
    
    print("\n✅ Data loaded and prepared successfully!")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (or multiple choices separated by comma): ").strip()
        
        if choice == '8':
            print("\n👋 Thank you for using Sales Prediction System!")
            break
        
        if choice == '7':
            # Train all models
            print("\n🔥 Training all models...")
            sales_model.train_linear_regression()
            sales_model.train_random_forest()
            sales_model.train_xgboost()
            sales_model.train_gradient_boosting()
            sales_model.train_prophet()
            sales_model.train_lstm()
            
            # Compare models
            comparison = sales_model.compare_models()
            
            # Ask if user wants to continue
            cont = input("\nWould you like to train more models? (y/n): ").strip().lower()
            if cont != 'y':
                break
        else:
            # Train selected models
            choices = [c.strip() for c in choice.split(',')]
            trained = train_selected_models(sales_model, choices)
            
            if trained:
                print(f"\n✅ Successfully trained: {', '.join(trained)}")
                
                # Show comparison if multiple models trained
                if len(sales_model.models) > 1:
                    print("\nWould you like to see model comparison? (y/n): ", end='')
                    if input().strip().lower() == 'y':
                        sales_model.compare_models()
            else:
                print("\n❌ Invalid choice. Please try again.")
            
            # Ask if user wants to continue
            cont = input("\nWould you like to train more models? (y/n): ").strip().lower()
            if cont != 'y':
                break
    
    return sales_model


def batch_mode(model_choices):
    """
    Run in batch mode with predefined model choices
    
    Args:
        model_choices: List of model numbers to train (e.g., ['1', '2', '3'])
    """
    print("\n🚀 Running in Batch Mode...")
    
    # Initialize and prepare data
    sales_model = SalesPredictionModel()
    sales_model.load_data()
    sales_model.feature_engineering()
    sales_model.prepare_features(target='total_amt_usd')
    sales_model.split_data()
    
    # Train selected models
    trained = train_selected_models(sales_model, model_choices)
    
    print(f"\n✅ Batch training complete: {', '.join(trained)}")
    
    # Compare models
    if len(sales_model.models) > 1:
        sales_model.compare_models()
    
    return sales_model


def quick_comparison():
    """
    Quick comparison of all models
    """
    print("\n🚀 Quick Comparison Mode - Training All Models...")
    
    # Initialize and prepare data
    sales_model = SalesPredictionModel()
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
    
    return sales_model, comparison


if __name__ == "__main__":
    import sys
    
    print("="*60)
    print("SALES PREDICTION SYSTEM - INTERACTIVE MODE")
    print("="*60)
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--quick':
            # Quick comparison mode
            model, comparison = quick_comparison()
        elif sys.argv[1] == '--batch':
            # Batch mode with specified models
            if len(sys.argv) > 2:
                model_choices = sys.argv[2].split(',')
                model = batch_mode(model_choices)
            else:
                print("Usage: python example_usage.py --batch 1,2,3")
                sys.exit(1)
        else:
            print("Unknown argument. Use --quick or --batch")
            sys.exit(1)
    else:
        # Interactive mode
        model = interactive_mode()
    
    print("\n" + "="*60)
    print("Session Complete!")
    print("="*60)
    print("\nYou can now use the trained models for predictions:")
    print("Example: predictions = model.predict('XGBoost', X_new)")
    print("="*60)
