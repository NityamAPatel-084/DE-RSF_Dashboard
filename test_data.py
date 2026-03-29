"""
Quick test script to verify data loading and basic functionality
"""

import pandas as pd
import os

print("="*60)
print("TESTING DATA LOADING")
print("="*60)

# Check if data files exist
data_path = '1.archive/'
files = ['orders.csv', 'accounts.csv', 'sales_reps.csv', 'region.csv', 'web_events.csv']

print("\nChecking data files...")
for file in files:
    filepath = os.path.join(data_path, file)
    if os.path.exists(filepath):
        df = pd.read_csv(filepath)
        print(f"✅ {file}: {df.shape[0]} rows, {df.shape[1]} columns")
    else:
        print(f"❌ {file}: NOT FOUND")

print("\n" + "="*60)
print("Data verification complete!")
print("="*60)
