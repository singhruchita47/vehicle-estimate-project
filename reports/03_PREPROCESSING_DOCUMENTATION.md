# Preprocessing Documentation
## Vehicle Price Estimation and Market Insights

### 1. Data Cleaning Workflow

The raw Quikr used car dataset contained various formatting inconsistencies, unparsed web-scraping artifacts, missing values, and corrupted text fields. The automated cleaning pipeline (`src/preprocess.py`) performs systematic sanitization:

```mermaid
flowchart TD
    A[Raw Dataset 892 Rows] --> B[1. Year Column Cleansing]
    B -->|Filter str.isnumeric| C[842 Rows]
    C --> D[2. Price Cleansing]
    D -->|Drop 'Ask For Price' & strip commas| E[819 Rows]
    E --> F[3. Kilometres Driven Cleansing]
    F -->|Extract token, strip 'kms' & commas| G[817 Rows]
    G --> H[4. Fuel Type Handling]
    H -->|Drop NaN fuel values| I[816 Rows]
    I --> J[5. Outlier Filtering]
    J -->|Filter Price < 60 Lakhs| K[815 Rows]
    K --> L[6. Deduplication]
    L -->|Drop 96 duplicate records| M[Clean Dataset: 719 Rows]
    M --> N[7. Feature Engineering]
    N --> O[Final Processed Output]
```

---

### 2. Detailed Cleansing Steps & Transformations

#### Step 1: Manufacturing Year Sanitation
* **Problem:** Text strings such as `"Zest"`, `"sale"`, `"TOUR"`, and `"150k"` were present in the `year` column due to comma-offset parsing during raw data collection.
* **Transformation:** Filtered using `df['year'].str.isnumeric()` and coerced to 32-bit integers. Records with non-numeric years were systematically removed.

#### Step 2: Price Cleansing
* **Problem:** 35 listings contained `"Ask For Price"` instead of quantitative values, and numerical prices contained commas (`"4,25,000"`).
* **Transformation:** Filtered out `"Ask For Price"`, removed commas using `.str.replace(',', '')`, and converted to integer target values.

#### Step 3: Odometer (`kms_driven`) Formatting
* **Problem:** String entries contained the suffix `" kms"` (e.g. `"45,000 kms"`), thousands separators, and some corrupted listings contained fuel names like `"Petrol"` in the mileage column.
* **Transformation:** Split string on whitespace, took the initial token, stripped commas, verified numeric integrity via `str.isnumeric()`, and cast to integer.

#### Step 4: Missing Fuel Types
* **Problem:** 55 records had missing (null) values in `fuel_type`.
* **Transformation:** Dropped null records using `df[~df['fuel_type'].isna()]`.

#### Step 5: High-Leverage Outlier Removal
* **Problem:** A single record for `Mahindra XUV500 W6` was listed at ₹ 85,00,003 (85 Lakhs). Standard market values for this vehicle range from ₹ 7 to ₹ 12 Lakhs. This extreme value produced substantial distortion in regression coefficients.
* **Transformation:** Imposed an empirical upper bound filter `df['Price'] < 60,00,000`.

#### Step 6: Deduplication
* **Problem:** Web-scraped repositories frequently re-scrape listings posted multiple times. 96 identical duplicate rows were detected.
* **Transformation:** Removed duplicate entries via `df.drop_duplicates()`, retaining 719 unique records.

#### Step 7: Model Name Tokenization
* **Problem:** Variant strings contained up to 10 tokens (e.g., `"Hyundai Santro Xing XO eRLX Euro III"`), which creates severe high-cardinality fragmentation with one-hot encoding.
* **Transformation:** Truncated model strings to the first three words (`df['name'].str.split(' ').str.slice(0, 3).str.join(' ')`), preserving model identity (e.g., `"Hyundai Santro Xing"`) without variant noise.

---

### 3. Feature Engineering

1. **`vehicle_age`:**
   $$\text{vehicle\_age} = 2024 - \text{year}$$
   Converts static calendar years into dynamic chronological depreciation age.
2. **`kms_per_year`:**
   $$\text{kms\_per\_year} = \frac{\text{kms\_driven}}{\max(\text{vehicle\_age}, 1)}$$
   Distinguishes high-intensity commercial/commuter usage from lightly driven garage vehicles.
3. **`usage_category`:**
   Categorizes vehicles into Low Usage (<35k km), Moderate Usage (35k–75k km), and High Usage (>75k km).

---

### 4. Categorical Encoding & Pipeline Integration
To prevent data leakage and support production deployment:
* Applied `ColumnTransformer` wrapping `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` on `['name', 'company', 'fuel_type']`.
* Numerical features (`['year', 'kms_driven']`) pass through as continuous features.
* Entire transformer and regression model are bundled into an end-to-end `sklearn.pipeline.Pipeline`, serialized as `models/vehicle_price_model.pkl`.
