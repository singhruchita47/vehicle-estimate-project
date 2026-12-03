# Dataset Documentation
## Vehicle Price Estimation and Market Insights

### 1. Dataset Origin & Background
* **Dataset Name:** Quikr Indian Used Car Listings Dataset (`quikr_car.csv`)
* **Domain:** Secondary Automotive Marketplace (India)
* **Currency:** Indian Rupees (₹ / INR)
* **Primary Scope:** Historical transaction listings capturing vehicle model specifications, manufacturer branding, purchase/manufacturing year, cumulative odometer readings, fuel types, and listing prices.
* **Raw Records:** 892 entries
* **Cleaned & Processed Records:** 719 entries

---

### 2. Schema Specification & Feature Descriptions

| Feature Name | Raw Data Type | Cleaned Data Type | Description | Example Values |
| :--- | :--- | :--- | :--- | :--- |
| `name` | string | string | Vehicle model name, standardized to 3 distinct tokens. | `Maruti Suzuki Swift`, `Hyundai Grand i10`, `Honda City 1.5` |
| `company` | string | string (Categorical) | Automotive manufacturer / brand name (25 unique brands). | `Maruti`, `Hyundai`, `Mahindra`, `Tata`, `Honda`, `Toyota` |
| `year` | string | integer | Manufacturing / purchase year of the vehicle. | `2017`, `2014`, `2018`, `2008` |
| `Price` | string | integer (Target) | Secondary marketplace listing resale price in INR (₹). | `325000`, `575000`, `180000` |
| `kms_driven` | string | integer | Cumulative odometer reading in kilometres. | `28000`, `45000`, `80000` |
| `fuel_type` | string | string (Categorical) | Powertrain fuel category (`Petrol`, `Diesel`, `LPG`). | `Petrol`, `Diesel`, `LPG` |

---

### 3. Engineered Features

| Feature Name | Formula / Derivation | Data Type | Analytical Utility |
| :--- | :--- | :--- | :--- |
| `vehicle_age` | `2024 - year` | integer | Measures chronological vehicle age to quantify annual depreciation. |
| `kms_per_year` | `kms_driven / max(vehicle_age, 1)` | float | Captures usage intensity (e.g. personal commuter vs. fleet usage). |
| `usage_category` | `kms_driven < 35k` (Low), `35k-75k` (Moderate), `> 75k` (High) | string | Stratifies vehicles into consumer-friendly wear tiers. |
| `age_category` | `0-5 yrs` (Nearly New), `6-10 yrs` (Mid-Age), `11+ yrs` (Older) | string | Categorizes market maturity and warranty status. |

---

### 4. Brand Coverage

The dataset encompasses 25 unique automotive brands covering budget, mid-range, SUV, and premium luxury segments:
* **High Volume Brands:** Maruti (221), Hyundai (139), Mahindra (97), Tata (65), Honda (60), Toyota (36).
* **Mid-Tier & International Brands:** Chevrolet (34), Renault (33), Ford (30), Volkswagen (19), Skoda (13).
* **Luxury & Specialty Brands:** Audi (11), BMW (8), Mini (8), Mercedes (6), Mitsubishi (6), Nissan (6), Datsun (7), Fiat (4), Force (4), Hindustan (3), Jaguar (2), Land Rover (1), Jeep (1), Volvo (1).
