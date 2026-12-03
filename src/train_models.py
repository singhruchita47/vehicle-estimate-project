"""
Vehicle Price Estimation and Market Insights
Machine Learning Model Development, Evaluation, and Serialization Module
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np

# Ensure stdout handles UTF-8 on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg') # Headless backend for web/server environments
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

def train_and_evaluate_models(data_path='data/processed/cleaned_car_data.csv'):
    print("=" * 60)
    print("Phase 2 & 3: Model Development, Evaluation, and Diagnostics")
    print("=" * 60)
    
    df = pd.read_csv(data_path)
    print(f"[*] Dataset loaded from {data_path}: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Generate and save brand-to-model mapping for frontend dropdowns
    brand_models = {}
    for company, group in df.groupby('company'):
        models = sorted(group['name'].unique().tolist())
        brand_models[company] = models
        
    os.makedirs('models', exist_ok=True)
    os.makedirs('static/img', exist_ok=True)
    
    with open('models/brand_models.json', 'w') as f:
        json.dump(brand_models, f, indent=4)
    print(f"[+] Brand-to-Model hierarchy saved to models/brand_models.json ({len(brand_models)} brands)")
    
    # Feature columns and Target
    feature_cols = ['name', 'company', 'year', 'kms_driven', 'fuel_type']
    target_col = 'Price'
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Train-test split (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)
    print(f"[*] Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
    
    # Column Preprocessor with OneHotEncoder handling unseen categories gracefully
    categorical_features = ['name', 'company', 'fuel_type']
    numerical_features = ['year', 'kms_driven']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'
    )
    
    # Candidate Regression Algorithms (3 Core Models)
    algorithms = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(max_depth=12, min_samples_split=5, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_features=0.5, random_state=42)
    }
    
    results = {}
    fitted_pipelines = {}
    
    kf = KFold(n_splits=5, shuffle=True, random_state=50)
    
    for name, regressor in algorithms.items():
        print(f"[*] Training & evaluating {name}...")
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', regressor)
        ])
        
        # Fit on training data
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        
        # Test predictions
        y_pred = pipeline.predict(X_test)
        
        # Regression metrics
        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))
        
        # Cross-validation R2 scores
        cv_scores = cross_val_score(pipeline, X, y, cv=kf, scoring='r2')
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
        
        results[name] = {
            'r2_score': round(r2, 4),
            'mae': round(mae, 2),
            'rmse': round(rmse, 2),
            'cv_mean_r2': round(cv_mean, 4),
            'cv_std_r2': round(cv_std, 4),
            'description': f"{name} model trained on 5 vehicle features."
        }
        print(f"    -> Test R2: {r2:.4f} | MAE: Rs.{mae:,.0f} | RMSE: Rs.{rmse:,.0f} | CV R2: {cv_mean:.4f} (+/- {cv_std:.4f})")
        
    # Select the best performing model based on test R2 score
    best_model_name = max(results.keys(), key=lambda k: results[k]['r2_score'])
    best_pipeline = fitted_pipelines[best_model_name]
    best_stats = results[best_model_name]
    print(f"\n[+] Champion Model Selected: {best_model_name} (R2 = {best_stats['r2_score']:.4f}, MAE = Rs.{best_stats['mae']:,.0f})")
    
    # Save best model pipeline
    model_save_path = 'models/vehicle_price_model.pkl'
    joblib.dump(best_pipeline, model_save_path)
    print(f"[+] Serialized model pipeline saved to {model_save_path}")

    # Export Random Forest trees + OneHotEncoder categories to compact JSON for pure-Python serverless inference
    if best_model_name == 'Random Forest':
        ohe = best_pipeline.named_steps['preprocessor'].named_transformers_['cat']
        rf = best_pipeline.named_steps['regressor']
        trees = []
        for est in rf.estimators_:
            t = est.tree_
            trees.append({
                'cl': t.children_left.tolist(),
                'cr': t.children_right.tolist(),
                'f': t.feature.tolist(),
                'th': [round(float(x), 4) for x in t.threshold.tolist()],
                'v': [round(float(x[0][0]), 2) for x in t.value.tolist()],
            })
        rf_payload = {
            'model_type': 'RandomForestRegressor',
            'cats': [c.tolist() for c in ohe.categories_],
            'trees': trees
        }
        rf_json_path = 'models/random_forest_model.json'
        with open(rf_json_path, 'w', encoding='utf-8') as f:
            json.dump(rf_payload, f, separators=(',', ':'))
        print(f"[+] Compact Random Forest JSON exported to {rf_json_path}")
    
    # Save metrics JSON for Web UI and Reports
    metrics_info = {
        'best_model': best_model_name,
        'best_metrics': best_stats,
        'all_models': results,
        'feature_names': feature_cols,
        'categorical_features': categorical_features,
        'numerical_features': numerical_features,
        'training_samples': len(X_train),
        'testing_samples': len(X_test),
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open('models/model_metrics.json', 'w') as f:
        json.dump(metrics_info, f, indent=4)
    print("[+] Model benchmark metrics saved to models/model_metrics.json")
    
    # Generate Diagnostic Visualizations
    generate_diagnostic_plots(fitted_pipelines, X_test, y_test, results, best_model_name, df)
    
    return best_pipeline, results

def generate_diagnostic_plots(pipelines, X_test, y_test, results, best_model_name, df):
    print("[*] Generating Diagnostic & Evaluation Visualizations...")
    
    # Plot style setup
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})
    
    # 1. Model Comparison Chart (R2, MAE, RMSE)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    model_names = list(results.keys())
    r2_vals = [results[m]['r2_score'] for m in model_names]
    mae_vals = [results[m]['mae'] / 1000 for m in model_names] # in thousands
    rmse_vals = [results[m]['rmse'] / 1000 for m in model_names] # in thousands
    
    # Colors highlighting best
    colors = ['#3b82f6' if m != best_model_name else '#10b981' for m in model_names]
    
    # Subplot 1: R2 Score
    axes[0].barh(model_names, r2_vals, color=colors)
    axes[0].set_title('R² Score (Higher is Better)', fontweight='bold')
    axes[0].set_xlim(0, 1.0)
    for i, v in enumerate(r2_vals):
        axes[0].text(v + 0.02, i, f"{v:.3f}", va='center', fontweight='bold')
        
    # Subplot 2: MAE
    axes[1].barh(model_names, mae_vals, color='#f59e0b')
    axes[1].set_title('Mean Absolute Error (₹ in Thousands, Lower is Better)', fontweight='bold')
    for i, v in enumerate(mae_vals):
        axes[1].text(v + 3, i, f"₹{v:.0f}k", va='center')
        
    # Subplot 3: RMSE
    axes[2].barh(model_names, rmse_vals, color='#ef4444')
    axes[2].set_title('RMSE (₹ in Thousands, Lower is Better)', fontweight='bold')
    for i, v in enumerate(rmse_vals):
        axes[2].text(v + 5, i, f"₹{v:.0f}k", va='center')
        
    plt.tight_layout()
    plt.savefig('static/img/model_comparison.png', dpi=200)
    plt.close()
    print("[+] Saved static/img/model_comparison.png")
    
    # 2. Actual vs. Predicted for Best Model
    best_pipe = pipelines[best_model_name]
    y_pred = best_pipe.predict(X_test)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test / 100000, y_pred / 100000, alpha=0.7, color='#2563eb', edgecolors='w', s=60, label='Test Vehicles')
    max_val = max(y_test.max(), y_pred.max()) / 100000 * 1.05
    plt.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Fit (Identity Line)')
    plt.title(f'Actual vs. Predicted Resale Price ({best_model_name})', fontweight='bold', fontsize=13)
    plt.xlabel('Actual Price (₹ Lakhs)', fontsize=11)
    plt.ylabel('Predicted Price (₹ Lakhs)', fontsize=11)
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.legend(frameon=True)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('static/img/actual_vs_predicted.png', dpi=200)
    plt.close()
    print("[+] Saved static/img/actual_vs_predicted.png")
    
    # 3. Residual Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred / 100000, residuals / 100000, alpha=0.7, color='#8b5cf6', edgecolors='w', s=60)
    plt.axhline(0, color='red', linestyle='--', linewidth=2)
    plt.title(f'Residuals vs. Fitted Values ({best_model_name})', fontweight='bold', fontsize=13)
    plt.xlabel('Predicted Price (₹ Lakhs)', fontsize=11)
    plt.ylabel('Residuals (Actual - Predicted, ₹ Lakhs)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('static/img/residual_plot.png', dpi=200)
    plt.close()
    print("[+] Saved static/img/residual_plot.png")
    
    # 4. Depreciation Curve (Price vs Vehicle Age)
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=df, x='vehicle_age', y=df['Price'] / 100000, hue='fuel_type', marker='o', errorbar=None, palette='Set1')
    plt.title('Vehicle Price Depreciation Curve Across Vehicle Age & Fuel Type', fontweight='bold', fontsize=13)
    plt.xlabel('Vehicle Age (Years)', fontsize=11)
    plt.ylabel('Mean Listing Price (₹ Lakhs)', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('static/img/depreciation_curve.png', dpi=200)
    plt.close()
    print("[+] Saved static/img/depreciation_curve.png")

if __name__ == '__main__':
    train_and_evaluate_models()
