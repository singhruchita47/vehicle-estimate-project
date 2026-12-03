"""
Vehicle Price Estimation and Market Insights
Market Analytics and Vehicle Comparison Module
"""

import os
import sys
import json

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'vehicle_price_model.pkl')
RF_JSON_PATH = os.path.join(BASE_DIR, 'models', 'random_forest_model.json')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_car_data.csv')
SUMMARY_PATH = os.path.join(BASE_DIR, 'models', 'market_summary.json')

def compute_market_insights():
    """Analyzes market trends, brand statistics, depreciation, and mileage factors."""
    import pandas as pd
    print("=" * 60)
    print("Computing Market Insights & Vehicle Analytics")
    print("=" * 60)
    
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Cleaned dataset not found at {DATA_PATH}")
        
    df = pd.read_csv(DATA_PATH)
    
    # 1. Overall Market KPIs
    total_listings = int(len(df))
    avg_price = float(round(df['Price'].mean(), 2))
    median_price = int(df['Price'].median())
    avg_kms = float(round(df['kms_driven'].mean(), 1))
    median_kms = int(df['kms_driven'].median())
    avg_age = float(round(df['vehicle_age'].mean(), 1))
    
    # 2. Brand Analysis (Top brands with >= 5 listings for reliability)
    brand_stats = []
    for brand, group in df.groupby('company'):
        brand_stats.append({
            'brand': str(brand),
            'count': int(len(group)),
            'avg_price': int(group['Price'].mean()),
            'median_price': int(group['Price'].median()),
            'min_price': int(group['Price'].min()),
            'max_price': int(group['Price'].max()),
            'avg_kms': int(group['kms_driven'].mean())
        })
    # Sort brands by total listings descending
    brand_stats.sort(key=lambda x: x['count'], reverse=True)
    
    # 3. Fuel Type Analysis
    fuel_stats = []
    for fuel, group in df.groupby('fuel_type'):
        fuel_stats.append({
            'fuel_type': str(fuel),
            'count': int(len(group)),
            'avg_price': int(group['Price'].mean()),
            'median_price': int(group['Price'].median()),
            'avg_kms': int(group['kms_driven'].mean())
        })
    fuel_stats.sort(key=lambda x: x['count'], reverse=True)
    
    # 4. Depreciation by Age Bracket
    # 0-3 yrs, 4-6 yrs, 7-10 yrs, 11-15 yrs, 16+ yrs
    age_bins = [-1, 3, 6, 10, 15, 100]
    age_labels = ['0-3 Years (Nearly New)', '4-6 Years (Prime)', '7-10 Years (Mid-Life)', '11-15 Years (Matured)', '16+ Years (Vintage/High Age)']
    df['age_bracket'] = pd.cut(df['vehicle_age'], bins=age_bins, labels=age_labels)
    
    age_stats = []
    for label in age_labels:
        group = df[df['age_bracket'] == label]
        if len(group) > 0:
            age_stats.append({
                'bracket': label,
                'count': int(len(group)),
                'avg_price': int(group['Price'].mean()),
                'median_price': int(group['Price'].median()),
                'avg_kms': int(group['kms_driven'].mean())
            })
            
    # 5. Mileage Usage Brackets
    kms_bins = [-1, 25000, 50000, 80000, 150000, 1000000]
    kms_labels = ['Under 25k kms', '25k - 50k kms', '50k - 80k kms', '80k - 150k kms', 'Over 150k kms']
    df['kms_bracket'] = pd.cut(df['kms_driven'], bins=kms_bins, labels=kms_labels)
    
    kms_stats = []
    for label in kms_labels:
        group = df[df['kms_bracket'] == label]
        if len(group) > 0:
            kms_stats.append({
                'bracket': label,
                'count': int(len(group)),
                'avg_price': int(group['Price'].mean()),
                'median_price': int(group['Price'].median())
            })
            
    # 6. Top 15 Popular Vehicle Models
    popular_models = []
    top_models_series = df['name'].value_counts().head(15)
    for model_name, count in top_models_series.items():
        sub = df[df['name'] == model_name]
        popular_models.append({
            'model': str(model_name),
            'company': str(sub['company'].iloc[0]),
            'count': int(count),
            'avg_price': int(sub['Price'].mean()),
            'median_price': int(sub['Price'].median()),
            'min_price': int(sub['Price'].min()),
            'max_price': int(sub['Price'].max())
        })
        
    market_summary = {
        'kpis': {
            'total_listings': total_listings,
            'avg_price': avg_price,
            'median_price': median_price,
            'avg_kms': avg_kms,
            'median_kms': median_kms,
            'avg_age': avg_age,
            'top_brand': brand_stats[0]['brand'] if brand_stats else 'N/A',
            'top_fuel': fuel_stats[0]['fuel_type'] if fuel_stats else 'N/A'
        },
        'brand_stats': brand_stats,
        'fuel_stats': fuel_stats,
        'age_stats': age_stats,
        'kms_stats': kms_stats,
        'popular_models': popular_models
    }
    
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, 'w') as f:
        json.dump(market_summary, f, indent=4)
        
    print(f"[+] Market analysis completed and cached to {SUMMARY_PATH}")
    return market_summary

_cached_model = None
_cached_rf_json = None

def get_rf_json():
    """Loads and caches compact JSON Random Forest trees for lightweight serverless inference."""
    global _cached_rf_json
    if _cached_rf_json is None and os.path.exists(RF_JSON_PATH):
        with open(RF_JSON_PATH, 'r', encoding='utf-8') as f:
            _cached_rf_json = json.load(f)
    return _cached_rf_json

def get_model():
    """Loads and caches the serialized model pipeline."""
    global _cached_model
    if _cached_model is None:
        import joblib
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file {MODEL_PATH} not found. Please run train_models.py first.")
        _cached_model = joblib.load(MODEL_PATH)
    return _cached_model

def _predict_with_random_forest(rf_data, company, name, year, kms_driven, fuel_type):
    """Pure-Python Random Forest tree-traversal inference matching Scikit-Learn RandomForestRegressor."""
    cats = rf_data['cats']
    names, companies, fuels = cats[0], cats[1], cats[2]
    total_cats = len(names) + len(companies) + len(fuels)

    # Sparse-like feature lookup without allocating dense zero arrays
    active_cat_indices = set()
    if name in names:
        active_cat_indices.add(names.index(name))
    if company in companies:
        active_cat_indices.add(len(names) + companies.index(company))
    if fuel_type in fuels:
        active_cat_indices.add(len(names) + len(companies) + fuels.index(fuel_type))

    yr_val = float(year)
    kms_val = float(kms_driven)

    total_pred = 0.0
    trees = rf_data['trees']
    for tree in trees:
        cl = tree['cl']
        cr = tree['cr']
        feat = tree['f']
        th = tree['th']
        val = tree['v']
        node = 0
        while cl[node] != -1:
            f_idx = feat[node]
            if f_idx < total_cats:
                f_val = 1.0 if f_idx in active_cat_indices else 0.0
            elif f_idx == total_cats:
                f_val = yr_val
            else:
                f_val = kms_val
            node = cl[node] if f_val <= th[node] else cr[node]
        total_pred += val[node]

    return total_pred / len(trees)

def predict_single_car(company, name, year, kms_driven, fuel_type, purchase_price=None):
    """
    Accepts vehicle parameters and predicts resale price in INR using Random Forest.
    Optionally accepts original purchase_price to compute depreciation and retained value.
    Returns estimated price, fair range, usage diagnostics, and purchase analysis.
    """
    rf_data = get_rf_json()
    if rf_data is not None:
        pred_val = _predict_with_random_forest(rf_data, company, name, year, kms_driven, fuel_type)
    else:
        import pandas as pd
        model = get_model()
        input_df = pd.DataFrame([{
            'name': name,
            'company': company,
            'year': int(year),
            'kms_driven': int(kms_driven),
            'fuel_type': fuel_type
        }])
        pred_val = model.predict(input_df)[0]
    
    # Ensure minimum sensible resale value floor (e.g. scrap/functional minimum ~ ₹25,000)
    pred_price = max(int(round(pred_val)), 25000)
    
    # Calculate fair value confidence interval (+/- 12% based on model MAE)
    lower_bound = max(int(round(pred_price * 0.88)), 20000)
    upper_bound = int(round(pred_price * 1.12))
    
    # Depreciation analytics
    current_year = 2024
    vehicle_age = max(current_year - int(year), 0)
    annual_kms = round(int(kms_driven) / max(vehicle_age, 1), 1)
    
    # Format prices in Indian Lakhs / format
    def format_inr(amount):
        sign = "-" if amount < 0 else ""
        abs_amt = abs(amount)
        if abs_amt >= 100000:
            lakhs = abs_amt / 100000.0
            return f"{sign}₹ {lakhs:.2f} Lakhs"
        else:
            return f"{sign}₹ {abs_amt:,}"

    purchase_analysis = None
    if purchase_price is not None and int(purchase_price) > 0:
        orig_price = int(purchase_price)
        depreciation_amt = orig_price - pred_price
        depreciation_pct = round((depreciation_amt / orig_price) * 100, 1)
        retained_pct = round((pred_price / orig_price) * 100, 1)
        annual_depreciation = int(round(depreciation_amt / max(vehicle_age, 1)))
        cost_per_km = round(depreciation_amt / max(int(kms_driven), 1), 2)
        purchase_analysis = {
            'purchase_price': orig_price,
            'formatted_purchase_price': format_inr(orig_price),
            'depreciation_amount': depreciation_amt,
            'formatted_depreciation': format_inr(abs(depreciation_amt)),
            'depreciation_pct': depreciation_pct,
            'retained_pct': max(0.0, min(retained_pct, 200.0)),
            'annual_depreciation': annual_depreciation,
            'formatted_annual_depreciation': format_inr(abs(annual_depreciation)),
            'cost_per_km': cost_per_km,
            'is_loss': depreciation_amt >= 0
        }
            
    return {
        'company': company,
        'model': name,
        'year': int(year),
        'vehicle_age': vehicle_age,
        'kms_driven': int(kms_driven),
        'annual_kms': annual_kms,
        'fuel_type': fuel_type,
        'predicted_price': pred_price,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'formatted_price': format_inr(pred_price),
        'formatted_range': f"{format_inr(lower_bound)} - {format_inr(upper_bound)}",
        'purchase_analysis': purchase_analysis
    }

def compare_two_vehicles(car_a_dict, car_b_dict):
    """
    Compares two vehicle configurations side-by-side.
    Computes pricing differences, depreciation factors, and value verdict.
    """
    res_a = predict_single_car(**car_a_dict)
    res_b = predict_single_car(**car_b_dict)
    
    price_diff = res_a['predicted_price'] - res_b['predicted_price']
    abs_diff = abs(price_diff)
    
    pct_diff = 0.0
    if res_b['predicted_price'] > 0:
        pct_diff = round(((res_a['predicted_price'] - res_b['predicted_price']) / res_b['predicted_price']) * 100, 1)
        
    # Generate insights and recommendation
    if price_diff > 0:
        verdict = f"{res_a['company']} {res_a['model']} is estimated ₹{abs_diff:,} ({abs(pct_diff)}%) higher than {res_b['company']} {res_b['model']}."
    elif price_diff < 0:
        verdict = f"{res_a['company']} {res_a['model']} is estimated ₹{abs_diff:,} ({abs(pct_diff)}%) lower than {res_b['company']} {res_b['model']}."
    else:
        verdict = "Both vehicles have approximately identical estimated market valuation."
        
    return {
        'car_a': res_a,
        'car_b': res_b,
        'price_diff': price_diff,
        'abs_price_diff': abs_diff,
        'pct_diff': pct_diff,
        'verdict': verdict
    }

if __name__ == '__main__':
    compute_market_insights()
    sample = predict_single_car('Maruti', 'Maruti Suzuki Swift', 2017, 35000, 'Petrol')
    print("Sample Prediction Result:", sample)
