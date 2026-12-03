"""
Vehicle Price Estimation and Market Insights
Flask Web Application Backend
"""

import os
import sys
import csv
import json
from flask import Flask, render_template, request, jsonify, send_from_directory

# Ensure stdout handles UTF-8 on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from src.analytics import (
    predict_single_car,
    compare_two_vehicles,
    compute_market_insights,
    SUMMARY_PATH,
    MODEL_PATH,
    DATA_PATH
)

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static')
)
app.config['SECRET_KEY'] = 'vehicle-price-estimation-secret-key-2024'

# Load brand to models hierarchy
BRAND_MODELS_PATH = os.path.join(BASE_DIR, 'models', 'brand_models.json')
METRICS_PATH = os.path.join(BASE_DIR, 'models', 'model_metrics.json')

def load_brand_models():
    if os.path.exists(BRAND_MODELS_PATH):
        with open(BRAND_MODELS_PATH, 'r') as f:
            return json.load(f)
    return {}

def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    return {}

def load_market_summary():
    if not os.path.exists(SUMMARY_PATH):
        return compute_market_insights()
    with open(SUMMARY_PATH, 'r') as f:
        return json.load(f)

# Ensure market summary and brand models exist on startup
brand_models_data = load_brand_models()
market_summary_data = load_market_summary()
metrics_data = load_metrics()

@app.route('/')
def index():
    """Main Price Estimator page."""
    companies = sorted(list(brand_models_data.keys()))
    default_company = companies[0] if companies else ''
    default_models = brand_models_data.get(default_company, [])
    
    return render_template(
        'index.html',
        companies=companies,
        default_company=default_company,
        default_models=default_models,
        kpis=market_summary_data.get('kpis', {})
    )

@app.route('/compare')
def compare():
    """Side-by-side vehicle comparison page."""
    companies = sorted(list(brand_models_data.keys()))
    default_company = companies[0] if companies else ''
    default_models = brand_models_data.get(default_company, [])
    return render_template(
        'compare.html',
        companies=companies,
        default_company=default_company,
        default_models=default_models
    )

@app.route('/models-evaluation')
def models_evaluation():
    """Machine Learning Models Comparison and Diagnostics page."""
    metrics = load_metrics()
    return render_template('models_eval.html', metrics=metrics)

@app.route('/data-explorer')
def data_explorer():
    """Interactive dataset explorer with search and filters."""
    if os.path.exists(DATA_PATH):
        records = []
        companies_set = set()
        fuel_set = set()
        with open(DATA_PATH, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                row['year'] = int(row['year'])
                row['Price'] = int(float(row['Price']))
                row['kms_driven'] = int(float(row['kms_driven']))
                row['vehicle_age'] = int(float(row['vehicle_age']))
                records.append(row)
                companies_set.add(row['company'])
                fuel_set.add(row['fuel_type'])
        companies = sorted(companies_set)
        fuel_types = sorted(fuel_set)
    else:
        records = []
        companies = []
        fuel_types = []
        
    return render_template(
        'explorer.html',
        records=records,
        companies=companies,
        fuel_types=fuel_types,
        total_records=len(records)
    )

@app.route('/documentation')
def documentation():
    """Documentation and Project Report Viewer."""
    return render_template('documentation.html')

# ================= API ENDPOINTS =================

@app.route('/api/brands', methods=['GET'])
def api_brands():
    """Returns all available vehicle brands."""
    companies = sorted(list(brand_models_data.keys()))
    return jsonify({'brands': companies})

@app.route('/api/models', methods=['GET'])
def api_models():
    """Returns models belonging to a specific brand."""
    brand = request.args.get('brand', '')
    models = brand_models_data.get(brand, [])
    return jsonify({'brand': brand, 'models': models})

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Calculates vehicle price estimation and return diagnostics."""
    data = request.get_json(silent=True) or request.form.to_dict()
    
    company = data.get('company')
    name = data.get('name') or data.get('model')
    year = data.get('year')
    kms_driven = data.get('kms_driven')
    fuel_type = data.get('fuel_type')
    raw_purchase_price = data.get('purchase_price')
    
    # Input validation
    errors = []
    if not company:
        errors.append("Vehicle Brand/Company is required.")
    if not name:
        errors.append("Vehicle Model is required.")
    try:
        year = int(year)
        if year < 1995 or year > 2026:
            errors.append("Year must be between 1995 and 2026.")
    except (ValueError, TypeError):
        errors.append("Manufacturing Year must be a valid number.")
        
    try:
        kms_driven = int(kms_driven)
        if kms_driven < 0 or kms_driven > 1000000:
            errors.append("Kilometres driven must be between 0 and 1,000,000 km.")
    except (ValueError, TypeError):
        errors.append("Kilometres driven must be a valid number.")
        
    if not fuel_type:
        errors.append("Fuel Type is required.")

    purchase_price = None
    if raw_purchase_price is not None and str(raw_purchase_price).strip() != '':
        try:
            purchase_price = int(float(str(raw_purchase_price).replace(',', '').strip()))
            if purchase_price <= 0 or purchase_price > 100000000:
                errors.append("Purchase price must be greater than ₹0 and up to ₹10 Crore.")
        except (ValueError, TypeError):
            errors.append("Purchase price must be a valid number.")
        
    if errors:
        return jsonify({'success': False, 'errors': errors}), 400
        
    try:
        prediction = predict_single_car(
            company=company,
            name=name,
            year=year,
            kms_driven=kms_driven,
            fuel_type=fuel_type,
            purchase_price=purchase_price
        )
        prediction['success'] = True
        return jsonify(prediction)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/compare', methods=['POST'])
def api_compare():
    """Side-by-side comparison API for two vehicle specifications."""
    data = request.get_json(silent=True) or {}
    car_a = data.get('car_a')
    car_b = data.get('car_b')
    
    if not car_a or not car_b:
        return jsonify({'success': False, 'error': 'Both car_a and car_b specifications are required.'}), 400
        
    try:
        comparison = compare_two_vehicles(car_a, car_b)
        comparison['success'] = True
        return jsonify(comparison)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/market-data', methods=['GET'])
def api_market_data():
    """Returns aggregated market statistics for charts."""
    summary = load_market_summary()
    return jsonify(summary)

@app.route('/api/models-metrics', methods=['GET'])
def api_models_metrics():
    """Returns ML benchmark evaluation metrics."""
    metrics = load_metrics()
    return jsonify(metrics)

if __name__ == '__main__':
    print("[*] Starting Vehicle Price Estimation Server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)
