"""
Script to create Train-Test-Validation split for Retail Sales Forecasting dataset
This script intelligently splits the data based on dataset size
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DataSplitter:
    """
    Intelligently splits dataset into train, validation, and test sets
    """
    
    def __init__(self, data_path='1.archive/', output_path='Split Dataset/'):
        """
        Initialize the data splitter
        
        Args:
            data_path: Path to original data files
            output_path: Path to save split datasets
        """
        self.data_path = data_path
        self.output_path = output_path
        self.file_mapping = {
            'orders': 'orders.csv',
            'accounts': 'accounts.csv',
            'sales_reps': 'sales_reps.csv',
            'region': 'region.csv',
            'web_events': 'web_events.csv'
        }
        self.split_info = {}
        
    def load_all_data(self):
        """Load all CSV files from archive"""
        print("\n📂 Loading datasets from 1.archive/...")
        self.data = {}
        
        for key, filename in self.file_mapping.items():
            filepath = os.path.join(self.data_path, filename)
            try:
                self.data[key] = pd.read_csv(filepath)
                print(f"✅ Loaded {key}.csv - Shape: {self.data[key].shape}")
            except FileNotFoundError:
                print(f"❌ Error: {filename} not found in {self.data_path}")
                raise
    
    def determine_split_ratio(self):
        """
        Determine optimal split ratio based on dataset size
        Returns: (train_ratio, val_ratio, test_ratio)
        """
        # Use the largest dataset to determine split
        largest_dataset = max(self.data.values(), key=lambda x: len(x))
        dataset_size = len(largest_dataset)
        
        print(f"\n📊 Dataset Size Analysis:")
        print(f"   Total Records (largest dataset): {dataset_size:,}")
        
        # Determine split ratio based on size
        if dataset_size < 100:
            # Small dataset: 70% train, 15% val, 15% test
            train_ratio, val_ratio, test_ratio = 0.70, 0.15, 0.15
            size_category = "SMALL"
        elif dataset_size < 1000:
            # Medium dataset: 75% train, 15% val, 10% test
            train_ratio, val_ratio, test_ratio = 0.75, 0.15, 0.10
            size_category = "MEDIUM"
        elif dataset_size < 10000:
            # Large dataset: 80% train, 10% val, 10% test
            train_ratio, val_ratio, test_ratio = 0.80, 0.10, 0.10
            size_category = "LARGE"
        else:
            # Very large dataset: 85% train, 8% val, 7% test
            train_ratio, val_ratio, test_ratio = 0.85, 0.08, 0.07
            size_category = "VERY LARGE"
        
        print(f"   Dataset Category: {size_category}")
        print(f"   Split Ratio - Train: {train_ratio*100}% | Val: {val_ratio*100}% | Test: {test_ratio*100}%")
        
        return train_ratio, val_ratio, test_ratio, size_category
    
    def split_dataset(self, df, train_ratio, val_ratio, test_ratio, time_based=False):
        """
        Split dataset into train, validation, and test sets
        
        Args:
            df: DataFrame to split
            train_ratio, val_ratio, test_ratio: Split ratios
            time_based: If True, uses chronological split (for time series data)
        
        Returns:
            train_df, val_df, test_df
        """
        n = len(df)
        
        if time_based:
            # Time-based split (for ordering data)
            train_size = int(n * train_ratio)
            val_size = int(n * val_ratio)
            
            train_df = df.iloc[:train_size]
            val_df = df.iloc[train_size:train_size + val_size]
            test_df = df.iloc[train_size + val_size:]
        else:
            # Random split
            train_size = int(n * train_ratio)
            val_size = int(n * val_ratio)
            
            indices = np.random.permutation(n)
            train_idx = indices[:train_size]
            val_idx = indices[train_size:train_size + val_size]
            test_idx = indices[train_size + val_size:]
            
            train_df = df.iloc[train_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)
        
        return train_df, val_df, test_df
    
    def save_splits(self, train_ratio, val_ratio, test_ratio, size_category):
        """Save all split datasets to output folder"""
        print(f"\n💾 Saving split datasets to '{self.output_path}'...")
        
        # Create subdirectories
        for subset in ['train', 'val', 'test']:
            path = os.path.join(self.output_path, subset)
            os.makedirs(path, exist_ok=True)
        
        # Split and save each dataset
        for key, filename in self.file_mapping.items():
            df = self.data[key]
            
            # For orders and web_events (time-based), use chronological split
            time_based = key in ['orders', 'web_events']
            
            train_df, val_df, test_df = self.split_dataset(
                df, train_ratio, val_ratio, test_ratio, time_based=time_based
            )
            
            # Save splits
            train_df.to_csv(os.path.join(self.output_path, 'train', f'{key}_train.csv'), index=False)
            val_df.to_csv(os.path.join(self.output_path, 'val', f'{key}_val.csv'), index=False)
            test_df.to_csv(os.path.join(self.output_path, 'test', f'{key}_test.csv'), index=False)
            
            print(f"   ✅ {key}:")
            print(f"      Train: {len(train_df)} rows saved to train/{key}_train.csv")
            print(f"      Val:   {len(val_df)} rows saved to val/{key}_val.csv")
            print(f"      Test:  {len(test_df)} rows saved to test/{key}_test.csv")
            
            # Store split info
            self.split_info[key] = {
                'train': len(train_df),
                'val': len(val_df),
                'test': len(test_df)
            }
    
    def generate_split_report(self, train_ratio, val_ratio, test_ratio, size_category):
        """Generate a detailed split report"""
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║     TRAIN-VALIDATION-TEST SPLIT REPORT                       ║
║     Retail Sales Forecasting Dataset                         ║
╚══════════════════════════════════════════════════════════════╝

📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

📊 DATASET CATEGORY: {size_category}

🔄 SPLIT CONFIGURATION:
   • Training Set:   {train_ratio*100:.1f}%
   • Validation Set: {val_ratio*100:.1f}%
   • Test Set:       {test_ratio*100:.1f}%

📈 DETAILED SPLIT INFORMATION:

"""
        for key in sorted(self.split_info.keys()):
            info = self.split_info[key]
            total = info['train'] + info['val'] + info['test']
            train_pct = (info['train'] / total * 100) if total > 0 else 0
            val_pct = (info['val'] / total * 100) if total > 0 else 0
            test_pct = (info['test'] / total * 100) if total > 0 else 0
            
            report += f"{key.upper()}:\n"
            report += f"  ├─ Train: {info['train']:,} rows ({train_pct:.1f}%)\n"
            report += f"  ├─ Val:   {info['val']:,} rows ({val_pct:.1f}%)\n"
            report += f"  └─ Test:  {info['test']:,} rows ({test_pct:.1f}%)\n"
            report += f"     Total: {total:,} rows\n\n"
        
        report += f"""
📁 OUTPUT STRUCTURE:
   Split Dataset/
   ├── train/
   │   ├── orders_train.csv
   │   ├── accounts_train.csv
   │   ├── sales_reps_train.csv
   │   ├── region_train.csv
   │   └── web_events_train.csv
   ├── val/
   │   ├── orders_val.csv
   │   ├── accounts_val.csv
   │   ├── sales_reps_val.csv
   │   ├── region_val.csv
   │   └── web_events_val.csv
   └── test/
       ├── orders_test.csv
       ├── accounts_test.csv
       ├── sales_reps_test.csv
       ├── region_test.csv
       └── web_events_test.csv

✅ Split generation completed successfully!

💡 USAGE NOTES:
   • Train set: Use to train your models (Linear Regression, Random Forest, XGBoost, etc.)
   • Val set: Use to validate and tune hyperparameters
   • Test set: Use for final model evaluation (never use for training!)
   • For time-series models (Prophet, LSTM): Use chronological splits
   • For other models: Random shuffling is used for robustness

"""
        return report
    
    def run(self):
        """Execute complete splitting workflow"""
        print("\n" + "="*60)
        print("🚀 INITIALIZING TRAIN-TEST-VALIDATION SPLIT")
        print("="*60)
        
        # Load data
        self.load_all_data()
        
        # Determine split ratios
        train_ratio, val_ratio, test_ratio, size_category = self.determine_split_ratio()
        
        # Split and save
        self.save_splits(train_ratio, val_ratio, test_ratio, size_category)
        
        # Generate report
        report = self.generate_split_report(train_ratio, val_ratio, test_ratio, size_category)
        
        # Save report
        report_path = os.path.join(self.output_path, 'SPLIT_REPORT.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(report)
        print(f"📄 Report saved to: {report_path}")


if __name__ == "__main__":
    splitter = DataSplitter()
    splitter.run()
