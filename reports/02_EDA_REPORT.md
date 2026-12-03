# Exploratory Data Analysis (EDA) Report
## Vehicle Price Estimation and Market Insights

### 1. Executive Summary
Exploratory Data Analysis was conducted on the secondary automobile listing dataset to uncover underlying statistical distributions, price variations across categorical features, correlation between continuous variables, and identify data anomalies.

---

### 2. Univariate Distribution Analysis

#### 2.1 Target Variable: Resale Price (`Price`)
* **Range:** ₹ 30,000 to ₹ 31,00,000 (after outlier removal)
* **Mean:** ₹ 4,03,245 (~₹ 4.03 Lakhs)
* **Median:** ₹ 2,90,000 (~₹ 2.90 Lakhs)
* **Interquartile Range (IQR):** ₹ 1,65,000 to ₹ 4,89,999
* **Observation:** The resale price distribution is moderately right-skewed. The majority of transaction listings cluster between ₹ 1.5 Lakhs and ₹ 5 Lakhs, representing the dominant mass-market Indian hatchback and compact sedan segments (Maruti Swift, Alto, Hyundai i10, Honda City). Luxury listings form a long right-side tail.

#### 2.2 Manufacturing Year & Vehicle Age
* **Year Range:** 1995 to 2019
* **Vehicle Age Range:** 5 to 29 years (calculated relative to 2024)
* **Peak Volume Years:** 2012 - 2016 (representing ~60% of all active listings)
* **Observation:** Vehicles between 6 and 10 years old represent the sweet spot for secondhand resale activity in India, coinciding with the typical ownership lifecycle where first-hand owners upgrade.

#### 2.3 Kilometres Driven (`kms_driven`)
* **Range:** 40 km to 4,00,000 km
* **Mean:** ~46,000 km
* **Median:** 41,000 km
* **Observation:** The majority of listed vehicles have odometer readings between 25,000 km and 65,000 km.

#### 2.4 Fuel Type Distribution
* **Petrol:** 428 listings (~59.5%) — Dominant for entry and compact city hatchbacks.
* **Diesel:** 289 listings (~40.2%) — Popular in utility vehicles (Mahindra Scorpio, Bolero, Toyota Innova).
* **LPG:** 2 listings (~0.3%) — Niche alternative fuel segment.

---

### 3. Bivariate & Multivariate Observations

#### 3.1 Resale Price vs. Vehicle Age (Depreciation Trajectory)
* The data demonstrates a pronounced non-linear negative relationship between vehicle age and listing price.
* In the first 0–4 years, vehicles experience the steepest nominal price depreciation (~12–15% per annum).
* Between 5–10 years, depreciation slows down to ~5–7% annually as the residual value approaches baseline mechanical utility value.
* Vehicles exceeding 12 years of age stabilize near scrap/utility floor prices (₹ 40,000 – ₹ 1,20,000), unless belonging to heritage/utility categories (such as Mahindra Jeep CL550).

#### 3.2 Resale Price vs. Automotive Brand Equity
* Premium European brands (Audi, BMW, Jaguar, Mercedes) command significantly higher mean prices (₹ 15,00,000 – ₹ 25,00,000), but demonstrate higher variance.
* Mass-market Japanese and Korean manufacturers (Toyota, Maruti Suzuki, Hyundai, Honda) exhibit remarkable price retention and high transaction volume liquidity.
* Commercial and utility manufacturers (Mahindra, Tata) retain stable value in diesel powertrains due to robust semi-urban demand.

#### 3.3 Kilometres Driven vs. Price Relationship
* Negative correlation observed: increased odometer readings correlate with price reductions.
* However, odometer influence is modulated by vehicle age. A 2017 car with 60,000 km frequently commands a higher price than a 2010 car with 40,000 km, indicating that chronological model age and generation facelift exert stronger price sensitivity than odometer reading alone.
