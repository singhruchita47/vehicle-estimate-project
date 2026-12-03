"""
Vehicle Price Estimation and Market Insights
Data Preprocessing and Feature Engineering Module
"""

import os
import pandas as pd
import numpy as np
import json

def clean_car_dataset(raw_path='data/raw/quikr_car.csv', output_path='data/processed/cleaned_car_data.csv'):
    print("=" * 60)
    print("Phase 1 & 2: Data Cleaning and Feature Engineering")
    print("=" * 60)
    
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")
        
    df_raw = pd.read_csv(raw_path)
    initial_shape = df_raw.shape
    print(f"[*] Raw dataset loaded: {initial_shape[0]} rows, {initial_shape[1]} columns")
    
    # 1. Clean 'year' column
    # Filter rows where year is numeric
    df = df_raw[df_raw['year'].str.isnumeric()].copy()
    df['year'] = df['year'].astype(int)
    print(f"[*] Filtered invalid years -> {len(df)} records remaining")
    
    # 2. Clean 'Price' column
    # Remove 'Ask For Price' and convert to integer
    df = df[df['Price'] != 'Ask For Price'].copy()
    df['Price'] = df['Price'].str.replace(',', '').astype(int)
    print(f"[*] Cleaned Price column -> {len(df)} records remaining")
    
    # 3. Clean 'kms_driven' column
    # Extract number before 'kms', remove commas, filter non-numeric
    kms_split = df['kms_driven'].str.split(' ').str.get(0).str.replace(',', '')
    df['kms_driven'] = kms_split
    df = df[df['kms_driven'].str.isnumeric()].copy()
    df['kms_driven'] = df['kms_driven'].astype(int)
    print(f"[*] Cleaned kms_driven column -> {len(df)} records remaining")
    
    # 4. Clean 'fuel_type' column
    # Drop rows with null fuel type
    df = df[~df['fuel_type'].isna()].copy()
    print(f"[*] Dropped null fuel types -> {len(df)} records remaining")
    
    # 5. Standardize vehicle model names to first 3 words
    # e.g., 'Hyundai Santro Xing XO eRLX' -> 'Hyundai Santro Xing'
    df['name'] = df['name'].str.split(' ').str.slice(0, 3).str.join(' ')
    
    # 6. Remove unrealistic price outlier (e.g., test listing at > 60 Lakhs for standard vehicle)
    # The Mahindra XUV500 listed at 85 Lakhs is an extreme anomaly
    outlier_count = len(df[df['Price'] >= 6000000])
    df = df[df['Price'] < 6000000].copy()
    if outlier_count > 0:
        print(f"[*] Removed {outlier_count} extreme price outlier(s) (Price >= 60 Lakhs)")
        
    # 7. Deduplicate records
    dup_count = df.duplicated().sum()
    print(f"[*] Found {dup_count} duplicate records")
    # We keep deduplicated records for clean statistical modeling
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[*] Deduplicated dataset -> {len(df)} records remaining")
    
    # 8. Feature Engineering
    # (a) Vehicle Age
    reference_year = 2024
    df['vehicle_age'] = reference_year - df['year']
    
    # (b) Kilometres Driven per year
    df['kms_per_year'] = (df['kms_driven'] / df['vehicle_age'].replace(0, 1)).round(1)
    
    # (c) Mileage Category
    def categorize_mileage(kms):
        if kms < 35000:
            return 'Low Usage'
        elif kms <= 75000:
            return 'Moderate Usage'
        else:
            return 'High Usage'
            
    df['usage_category'] = df['kms_driven'].apply(categorize_mileage)
    
    # (d) Vehicle Age Category
    def categorize_age(age):
        if age <= 5:
            return 'Nearly New (0-5 yrs)'
        elif age <= 10:
            return 'Mid-Age (6-10 yrs)'
        else:
            return 'Older (11+ yrs)'
            
    df['age_category'] = df['vehicle_age'].apply(categorize_age)
    
    # Ensure directory exists and save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[+] Cleaned and engineered dataset successfully saved to: {output_path}")
    print(f"[*] Final Shape: {df.shape}")
    print(df.head())
    
    # Save preprocessing summary stats for reports
    summary_data = {
        "raw_records": initial_shape[0],
        "final_records": df.shape[0],
        "removed_records": initial_shape[0] - df.shape[0],
        "unique_companies": int(df['company'].nunique()),
        "unique_models": int(df['name'].nunique()),
        "min_price": int(df['Price'].min()),
        "max_price": int(df['Price'].max()),
        "median_price": int(df['Price'].median()),
        "mean_price": float(round(df['Price'].mean(), 2)),
        "min_kms": int(df['kms_driven'].min()),
        "max_kms": int(df['kms_driven'].max()),
        "median_kms": int(df['kms_driven'].median()),
        "fuel_distribution": df['fuel_type'].value_counts().to_dict(),
        "top_companies": df['company'].value_counts().head(10).to_dict()
    }
    
    summary_file = 'data/processed/preprocessing_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=4)
    print(f"[+] Summary saved to {summary_file}")
    
    return df

if __name__ == '__main__':
    clean_car_dataset()
