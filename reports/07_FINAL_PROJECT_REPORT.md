# Final Project Report
## Vehicle Price Estimation and Market Insights

**Project Domain:** Machine Learning, Data Science, Predictive Analytics and Business Intelligence  
**System Name:** AutoValuate AI  
**Deployment Platform:** Flask REST API & Web Application  

---

### 1. Problem Definition & Objectives

The secondary vehicle resale market in India is characterized by severe information asymmetry. Unlike new cars with fixed Manufacturer's Suggested Retail Prices (MSRP), pre-owned vehicle pricing is influenced by complex interactions among vehicle brand equity, specific model variants, cumulative odometer wear, chronological age, fuel powertrain, and historical maintenance. Buyers often face the risk of overpaying, while private sellers and dealership brokers struggle to set competitive, fair-market asking prices.

The objective of this project was to:
1. Ingest, sanitize, and engineer features from historical Indian used-car listings.
2. Formulate, benchmark, and evaluate multiple machine learning regression models.
3. Deploy the champion model within an interactive, full-stack web application that delivers instantaneous valuations in Indian Rupees (₹), fair market confidence bands, and visual market intelligence.

---

### 2. End-to-End Methodology

```mermaid
flowchart LR
    A[Raw Quikr Dataset] --> B[Data Cleaning & Sanitation]
    B --> C[Feature Engineering & Tokenization]
    C --> D[ColumnTransformer Pipeline]
    D --> E[Multi-Model ML Benchmarking]
    E --> F[Model Evaluation & Diagnostics]
    F --> G[Flask Backend & REST API]
    G --> H[Interactive Web Application]
```

#### 2.1 Data Cleansing
* Filtered text-polluted `year` entries (892 raw $\rightarrow$ 842 records).
* Extracted and converted unpriced `"Ask For Price"` listings (842 $\rightarrow$ 819 records).
* Cleaned `kms_driven` suffixes and stripped formatting characters (819 $\rightarrow$ 817 records).
* Purged missing `fuel_type` rows (817 $\rightarrow$ 816 records).
* Eliminated artificial price entry anomaly (> ₹ 60 Lakhs for standard utility car).
* Deduplicated 96 duplicate listings, resulting in 719 verified records.

#### 2.2 Feature Engineering
* Calculated `vehicle_age = 2024 - year`.
* Calculated `kms_per_year = kms_driven / max(vehicle_age, 1)`.
* Standardized vehicle model strings to 3 tokens (e.g. `Maruti Suzuki Swift`).
* Formulated usage intensity and age bracket categorizations.

#### 2.3 Model Development & Evaluation
* Implemented `Pipeline` incorporating `OneHotEncoder(handle_unknown='ignore')` and continuous passthrough.
* Benchmarked 6 algorithms: Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, and Gradient Boosting.
* Deployed Linear Regression as the production champion model with test $R^2 = 0.5520$, 5-Fold Cross-Validation $R^2 = 0.6456$, and Mean Absolute Error of ₹ 1,19,193.

---

### 3. Application Architecture & Functionality

The completed web application (`app.py`) provides 6 integrated modules:
1. **Price Estimator (`/`):** Dynamic cascading dropdowns for 25 brands, real-time age calculation, interactive odometer slider, fuel selector, instant valuation card with Lakhs and Rupee formatting, fair market range, and compliance disclaimer.
2. **Market Insights Dashboard (`/insights`):** Interactive Chart.js visualisations for Top 10 Brand Resale Values, Depreciation Decay Curve, Mileage Impact Brackets, Fuel Share Doughnut, and Popular Models.
3. **Vehicle Comparison Tool (`/compare`):** Side-by-side specification comparator for two vehicles (e.g. Swift vs. i20) calculating delta in price, age, odometer, and analytical valuation verdict.
4. **ML Models & Diagnostics Hub (`/models-evaluation`):** Comparative benchmark table and embedded diagnostic plots (Multi-metric bar chart, Actual vs. Predicted scatter, Residual errors, Depreciation curve).
5. **Dataset Explorer (`/data-explorer`):** Searchable, filterable interactive table of all 719 clean listing records.
6. **Documentation Portal (`/documentation`):** Complete digital project guide documentation.

---

### 4. Limitations of the Available Dataset

1. **Geographic Locality:** The dataset lacks explicit geographic state/city attributes. Road taxes, state registration costs, and regional demand (e.g. Delhi-NCR diesel bans vs. hilly terrain 4x4 demand) cannot be directly modeled.
2. **Vehicle Condition Nuances:** Important physical conditions such as accidental damage, insurance claim history, tire wear, and service center records are unrecorded.
3. **Luxury Class Representation:** High-end luxury cars (Audi, Jaguar, BMW) constitute a smaller fraction of listings, leading to slightly wider confidence intervals for premium segments.

---

### 5. Future Scope & Roadmap

1. **Integration of Regional RTO Data:** Ingesting city-level road tax and RTO registration zones to refine local market valuations.
2. **Image-Based Damage Assessment:** Incorporating computer vision models to assess vehicle exterior body panels, scratch depth, and paint quality via uploaded photos.
3. **Real-Time Scraping Ingestion:** Establishing automated daily scrapers from major portals (CarWale, Spinny, Cars24) to keep valuation models synchronized with active market transactions.

---

### 6. Reproducible Execution Instructions

To execute the project locally:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run data cleaning and model training (if modifying data)
python src/preprocess.py
python src/train_models.py
python src/analytics.py

# 3. Launch Web Application
python app.py
# Or using the orchestrator:
python run.py
```

Access the web application at: `http://127.0.0.1:5000`
