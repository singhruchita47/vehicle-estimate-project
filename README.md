# 🚗 AutoValuate AI — Vehicle Price Estimation & Depreciation Analyzer

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-2563eb?style=for-the-badge&logo=vercel&logoColor=white)](https://vichel.vercel.app)
[![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12%20|%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-5.3-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white)](https://getbootstrap.com/)

**AutoValuate AI** is an end-to-end Machine Learning web application that estimates used-car resale values in **Indian Rupees (₹ / INR)** and tracks personal vehicle depreciation against your original purchase price.

🔗 **Live Application:** **[https://vichel.vercel.app](https://vichel.vercel.app)**  
📂 **Repository:** **[https://github.com/singhruchita47/vehicle-estimate-project](https://github.com/singhruchita47/vehicle-estimate-project)**

---

## ✨ Key Features

### 1. AI Resale Price & Depreciation Estimator (`/`)
- **Cascading Brand & Model Selection:** Covers **25 automobile brands** (Maruti, Hyundai, Honda, Toyota, Mahindra, Ford, Tata, Audi, BMW, etc.) with dynamic model loading via `/api/models`.
- **Placeholder-First Clean Inputs:**
  - **Purchase Price (Bought For in ₹):** Optional input with quick chips (`₹ 4L`, `₹ 6L`, `₹ 8L`, `₹ 10L`, `₹ 15L`) to compare your buying price against current market value.
  - **Manufacturing Year:** Automatically computes vehicle age in years.
  - **Kilometres Driven:** Synchronized number input, range slider, and quick-select presets.
  - **Fuel Type:** Interactive selector for `Petrol`, `Diesel`, and `LPG`.
- **Instant Valuation & Purchase Breakdown (`POST /api/predict`):**
  - Displays estimated resale price in Indian **Lakhs** (`₹ 3.28 Lakhs`) and exact **INR** (`₹ 327,885`), along with a **Fair Market Value Range** (`±12%`).
  - **Purchase vs. Resale Breakdown:** Calculates **Total Depreciation (₹ & %)**, **Value Retained (%)** progress bar, **Average Annual Drop (₹/yr)**, and **Depreciation Cost per km (₹/km)**.

### 2. Side-by-Side Vehicle Comparator (`/compare`)
- Compare any two vehicle configurations head-to-head (`POST /api/compare`) with quick presets (`Swift vs i20`, `City vs Verna`).
- Displays exact price variance (`₹` and `%`), age difference, odometer gap, annual usage intensity, and an automated valuation verdict.

### 3. ML Model Benchmarking & Evaluation Hub (`/models-evaluation`)
- Compares **3 core regression algorithms** on an identical 80/20 train-test split (`575` train / `144` test) and **5-Fold Cross-Validation**:
  - **Random Forest Regressor (Champion Deployed Model)** — averages 100 Decision Trees to capture non-linear vehicle age/price depreciation accurately
  - Linear Regression (OLS Baseline)
  - Decision Tree Regressor
- Includes diagnostic plots:
  - [`static/img/model_comparison.png`](static/img/model_comparison.png)
  - [`static/img/actual_vs_predicted.png`](static/img/actual_vs_predicted.png)
  - [`static/img/residual_plot.png`](static/img/residual_plot.png)
  - [`static/img/depreciation_curve.png`](static/img/depreciation_curve.png)

### 4. Historical Dataset Explorer (`/data-explorer`)
- Search and filter all **719 cleaned vehicle listings** by model keyword, manufacturer brand, and fuel type.

### 5. Project Documentation Portal (`/documentation`)
- Built-in tabbed viewer covering the problem statement, exploratory data analysis, preprocessing steps, model architecture, evaluation metrics, and limitations.

---

## 📊 Model Evaluation Summary

| Algorithm | Test $R^2$ | MAE (₹) | RMSE (₹) | 5-Fold CV $R^2$ (± Std) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.7719** | **₹ 83,228** | **₹ 1,32,291** | **0.6060 (±0.1151)** | **Champion (Deployed)** |
| Linear Regression | 0.7350 | ₹ 1,01,074 | ₹ 1,42,612 | 0.6318 (±0.0965) | Benchmarked |
| Decision Tree | 0.4815 | ₹ 1,36,460 | ₹ 1,99,462 | 0.4360 (±0.1206) | Benchmarked |

**Why Random Forest Won:** Linear Regression only captures straight-line relationships, whereas used-car prices drop non-linearly with age and kilometres driven. Random Forest combines 100 independent Decision Trees and averages their predictions, achieving the highest $R^2$ (**0.7719**) and the lowest MAE (**₹ 83,228**) & RMSE (**₹ 1,32,291**).

---

## 🏗️ Project Architecture

```text
vehicle-estimate-project/
├── app.py                                # Flask web application & REST API
├── run.py                                # CLI orchestrator for preprocessing, training & server
├── requirements.txt                      # Lightweight Flask runtime dependencies (Vercel-ready)
├── requirements-dev.txt                  # Full ML training dependencies (pandas, sklearn, etc.)
├── data/
│   ├── raw/quikr_car.csv                 # Raw historical used-car listings (892 rows)
│   └── processed/
│       ├── cleaned_car_data.csv          # Cleaned & engineered dataset (719 rows, 10 cols)
│       └── preprocessing_summary.json    # Data cleaning summary statistics
├── models/
│   ├── random_forest_model.json          # Compact exported Random Forest trees for serverless inference
│   ├── vehicle_price_model.pkl           # Serialized Scikit-Learn Random Forest pipeline
│   ├── brand_models.json                 # Brand-to-Model hierarchy (25 brands)
│   ├── model_metrics.json                # Benchmark evaluation metrics (3 models)
│   └── market_summary.json               # Aggregated dataset KPIs
├── src/
│   ├── preprocess.py                     # Data cleaning, outlier removal & feature engineering
│   ├── train_models.py                   # Model training, 5-fold CV & diagnostic plots
│   └── analytics.py                      # Pure-Python inference, depreciation & comparison logic
├── static/
│   ├── css/style.css                     # Royal Blue & Obsidian custom theme
│   ├── js/app.js                         # Client-side UI helpers
│   └── img/                              # Saved evaluation & diagnostic plots
├── templates/
│   ├── base.html                         # Master responsive layout
│   ├── index.html                        # Resale price & depreciation estimator
│   ├── compare.html                      # Side-by-side vehicle comparator
│   ├── models_eval.html                  # ML benchmark & diagnostic plots page
│   ├── explorer.html                     # Searchable dataset explorer
│   └── documentation.html                # Project documentation viewer
└── reports/                              # Complete Project Guide documentation deliverables
```

---

## 🚀 Local Setup & Execution

### 1. Clone the Repository
```bash
git clone https://github.com/singhruchita47/vehicle-estimate-project.git
cd vehicle-estimate-project
```

### 2. Install Dependencies & Run the Web App
```bash
# Runtime only (uses lightweight pre-trained weights)
pip install -r requirements.txt
python app.py
```

*(Optional — to re-run data cleaning, model training, and diagnostic plot generation locally:)*
```bash
pip install -r requirements-dev.txt
python src/preprocess.py
python src/train_models.py
python src/analytics.py
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

---

## ☁️ Vercel Production Deployment

For serverless efficiency on Vercel, the trained `RandomForestRegressor` (100 trees) + `OneHotEncoder` categories are exported to [`models/random_forest_model.json`](models/random_forest_model.json). This enables pure-Python tree-traversal inference with exact Scikit-Learn parity using only lightweight Flask runtime dependencies (`< 5 MB`).

```bash
vercel --prod
```

---

## 📋 Project Guide Deliverables

| # | Deliverable | Location |
| :-: | :--- | :--- |
| 1 | Source Code | [`app.py`](app.py), [`src/`](src/), [`templates/`](templates/), [`static/`](static/) |
| 2 | Dataset Documentation | [`reports/01_DATASET_DOCUMENTATION.md`](reports/01_DATASET_DOCUMENTATION.md) |
| 3 | Exploratory Data Analysis (EDA) Report | [`reports/02_EDA_REPORT.md`](reports/02_EDA_REPORT.md) |
| 4 | Preprocessing Documentation | [`reports/03_PREPROCESSING_DOCUMENTATION.md`](reports/03_PREPROCESSING_DOCUMENTATION.md) |
| 5 | Model Documentation & Rationale | [`reports/04_MODEL_DOCUMENTATION.md`](reports/04_MODEL_DOCUMENTATION.md) |
| 6 | Evaluation Report | [`reports/05_EVALUATION_REPORT.md`](reports/05_EVALUATION_REPORT.md) |
| 7 | Market Analysis Report | [`reports/06_MARKET_ANALYSIS_REPORT.md`](reports/06_MARKET_ANALYSIS_REPORT.md) |
| 8 | Final Project Report | [`reports/07_FINAL_PROJECT_REPORT.md`](reports/07_FINAL_PROJECT_REPORT.md) |
| 9 | Presentation Slides & Demo Guide | [`reports/08_PRESENTATION_SLIDES.md`](reports/08_PRESENTATION_SLIDES.md) |
| 10 | Live Deployed Application | [https://vichel.vercel.app](https://vichel.vercel.app) |

---

## ⚖️ Disclaimer

Estimated resale prices generated by this application are statistical approximations derived from historical listing data. They do not represent certified or guaranteed valuations; actual transaction prices depend on physical inspection, service history, accident records, and regional market conditions.
