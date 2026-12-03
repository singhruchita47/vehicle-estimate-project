# Vehicle Price Estimation and Market Insights (AutoValuate AI)

[![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12%20|%203.13-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask%203.1-black.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn%201.9-orange.svg)](https://scikit-learn.org/)
[![Chart.js](https://img.shields.io/badge/Visualization-Chart.js%204.4-yellow.svg)](https://www.chartjs.org/)
[![Bootstrap](https://img.shields.io/badge/UI-Bootstrap%205.3-purple.svg)](https://getbootstrap.com/)

An end-to-end Machine Learning, Data Science, and Business Intelligence web application that predicts used-car resale valuations in Indian Rupees (₹ / INR) and uncovers market dynamics across 25 automobile manufacturers.

Built in strict compliance with the **Vehicle Price Estimation and Market Insights Project Guide**.

---

## 🌟 Key Application Features

1. **AI Resale Price Estimator (`/`)**:
   - Dynamic cascading brand and model dropdowns (select a brand $\rightarrow$ models automatically populate).
   - Interactive manufacturing year selection and real-time vehicle age badge.
   - Interactive dual-control odometer slider and number input with quick distance chips.
   - Powertrain fuel selector (Petrol, Diesel, LPG).
   - Instant machine learning valuation output in Indian Lakhs (e.g., `₹ 3.31 Lakhs`) and full INR (`₹ 3,31,397`).
   - Fair Market Value Range confidence band (`₹ Min - ₹ Max`).
   - Legal disclaimer banner indicating that predicted prices are statistical estimates.

2. **Market Insights & Analytics Dashboard (`/insights`)**:
   - Real-time interactive Chart.js visualizations:
     - Top 10 Automobile Brands by Average Resale Value.
     - Price Depreciation Decay Curve over Vehicle Age (0 to 18 years).
     - Kilometres Driven vs. Valuation Tiers (<25k, 25k-50k, 50k-80k, 80k-150k km).
     - Fuel Type Market Share & Price Dynamics.
     - Top 12 Most Frequently Listed Models in the Secondary Market.
   - Comprehensive tabular summary of all 25 brands with sortable statistics.

3. **Side-by-Side Vehicle Comparator (`/compare`)**:
   - Compares two distinct vehicle specifications head-to-head (e.g. Maruti Swift vs. Hyundai i20).
   - Generates delta price variance (₹ and %), age difference, odometer gap, and usage intensity.
   - Smart analytical verdict explaining the underlying valuation rationale.

4. **Machine Learning Model Benchmark & Diagnostics (`/models-evaluation`)**:
   - Benchmark matrix evaluating 6 regression algorithms:
     - Linear Regression (OLS)
     - Ridge Regression ($L_2$)
     - Lasso Regression ($L_1$)
     - Decision Tree Regressor
     - Random Forest Regressor (Ensemble Bagging)
     - Gradient Boosting Regressor (Ensemble Boosting)
   - Diagnostic visual plots:
     - Algorithm Comparison Matrix (`model_comparison.png`)
     - Actual vs. Predicted Regression Fit (`actual_vs_predicted.png`)
     - Residual Error Distribution (`residual_plot.png`)
     - Price Depreciation Curve (`depreciation_curve.png`)

5. **Historical Dataset Explorer (`/data-explorer`)**:
   - Searchable, filterable interactive table of 719 verified listings.
   - Filter by brand, fuel type, and live keyword search.

6. **Project Documentation Portal (`/documentation`)**:
   - Integrated viewer for all project guide phases, methodology, and submission requirements.

---

## 📂 Project Structure

```
vichel/
├── data/
│   ├── raw/quikr_car.csv                 # Raw used-car listing dataset
│   └── processed/
│       ├── cleaned_car_data.csv          # Cleaned & feature-engineered dataset (719 rows, 10 cols)
│       └── preprocessing_summary.json    # Summary statistics of cleaning operations
├── models/
│   ├── vehicle_price_model.pkl           # Champion Scikit-Learn Pipeline
│   ├── brand_models.json                 # Brand-to-Model hierarchy mapping
│   ├── model_metrics.json                # Benchmark metrics for all 6 models
│   └── market_summary.json               # Aggregated market KPI data for dashboards
├── src/
│   ├── preprocess.py                     # Data cleaning, outlier filtering, feature engineering
│   ├── train_models.py                   # Model training, 5-fold CV, diagnostic plot generation
│   └── analytics.py                      # Market analytics, single prediction & comparison engine
├── static/
│   ├── css/style.css                     # Modern custom styling, cards & theme
│   ├── js/app.js                         # Global client-side helpers
│   └── img/                              # Diagnostic evaluation charts
│       ├── model_comparison.png
│       ├── actual_vs_predicted.png
│       ├── residual_plot.png
│       └── depreciation_curve.png
├── templates/
│   ├── base.html                         # Master layout with responsive navbar & footer
│   ├── index.html                        # Resale price estimator interface
│   ├── insights.html                     # Market insights dashboard (Chart.js)
│   ├── compare.html                      # Side-by-side vehicle comparison tool
│   ├── models_eval.html                  # ML model evaluation & diagnostics hub
│   ├── explorer.html                     # Interactive historical listing explorer
│   └── documentation.html                # Project documentation viewer
├── reports/
│   ├── 01_DATASET_DOCUMENTATION.md       # Dataset source, schema & features
│   ├── 02_EDA_REPORT.md                  # Exploratory Data Analysis findings
│   ├── 03_PREPROCESSING_DOCUMENTATION.md # Cleaning & engineering methods
│   ├── 04_MODEL_DOCUMENTATION.md         # Algorithms & selection rationale
│   ├── 05_EVALUATION_REPORT.md           # R², MAE, RMSE & diagnostic plots
│   ├── 06_MARKET_ANALYSIS_REPORT.md      # Pricing patterns across categories
│   ├── 07_FINAL_PROJECT_REPORT.md        # Comprehensive final report
│   └── 08_PRESENTATION_SLIDES.md         # Final presentation slides & demo guide
├── app.py                                # Flask web server & REST API
├── run.py                                # Orchestrator CLI runner
├── requirements.txt                      # Project dependencies
└── README.md                             # Project documentation
```

---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites
- Python 3.10+ (Tested on Python 3.13)
- Windows / macOS / Linux

### 2. Installation
```bash
# Clone or navigate to the project directory
cd c:\Users\91626\OneDrive\Desktop\vichel

# Install required dependencies
pip install -r requirements.txt
```

### 3. Running Preprocessing & Training (Optional - Pretrained models included)
To regenerate clean data, retrain all ML algorithms, and regenerate evaluation plots:
```bash
python src/preprocess.py
python src/train_models.py
python src/analytics.py
```

### 4. Starting the Web Application
```bash
# Launch via Flask
python app.py

# Or launch via Orchestrator CLI
python run.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 📊 Model Evaluation Summary

| Algorithm | Test $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | 5-Fold CV Mean $R^2$ ($\pm$ Std) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **0.5520** | **₹ 1,19,193** | **₹ 1,91,684** | **0.6456 (&plusmn;0.0607)** | **Champion (Deployed)** |
| **Lasso Regression** | 0.5512 | ₹ 1,17,744 | ₹ 1,91,850 | 0.5617 (&plusmn;0.0550) | Benchmarked |
| **Gradient Boosting** | 0.5407 | ₹ 1,16,591 | ₹ 1,94,072 | 0.5600 (&plusmn;0.0464) | Benchmarked |
| **Random Forest** | 0.5181 | ₹ 1,21,236 | ₹ 1,98,808 | 0.5372 (&plusmn;0.0312) | Benchmarked |
| **Ridge Regression** | 0.4482 | ₹ 1,46,862 | ₹ 2,12,724 | 0.4740 (&plusmn;0.0094) | Benchmarked |
| **Decision Tree** | 0.3407 | ₹ 1,51,267 | ₹ 2,32,524 | 0.4564 (&plusmn;0.1422) | Benchmarked |

---

## 📋 Project Guide Submission Requirements Checklist

| Requirement # | Required Deliverable | Project Asset Location |
| :---: | :--- | :--- |
| **1** | Complete and organised source code | `app.py`, `src/`, `templates/`, `static/` |
| **2** | Dataset documentation | [`reports/01_DATASET_DOCUMENTATION.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/01_DATASET_DOCUMENTATION.md) |
| **3** | EDA report with visualisations & observations | [`reports/02_EDA_REPORT.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/02_EDA_REPORT.md) |
| **4** | Preprocessing documentation | [`reports/03_PREPROCESSING_DOCUMENTATION.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/03_PREPROCESSING_DOCUMENTATION.md) |
| **5** | Model documentation & rationale | [`reports/04_MODEL_DOCUMENTATION.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/04_MODEL_DOCUMENTATION.md) |
| **6** | Evaluation report (MAE, RMSE, $R^2$, diagnostic plots) | [`reports/05_EVALUATION_REPORT.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/05_EVALUATION_REPORT.md) |
| **7** | Market analysis report across categories | [`reports/06_MARKET_ANALYSIS_REPORT.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/06_MARKET_ANALYSIS_REPORT.md) |
| **8** | Working price estimation application | Live web application on `http://127.0.0.1:5000` |
| **9** | GitHub repository setup instructions | [`README.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/README.md) |
| **10** | Comprehensive project report | [`reports/07_FINAL_PROJECT_REPORT.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/07_FINAL_PROJECT_REPORT.md) |
| **11** | Final presentation slides & demo guide | [`reports/08_PRESENTATION_SLIDES.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/reports/08_PRESENTATION_SLIDES.md) |
| **12** | Deployment & execution instructions | [`README.md`](file:///c:/Users/91626/OneDrive/Desktop/vichel/README.md) & web documentation portal |

---

## ⚖️ Legal & Valuation Disclaimer
Predicted resale prices generated by this system are statistical approximations derived from machine learning regression models on historical listing data. They do not constitute certified or guaranteed financial appraisals. Final vehicle transaction valuations depend on physical condition, accidental history, tire health, service records, and local state taxation.
#   v e h i c l e - e s t i m a t e - p r o j e c t  
 