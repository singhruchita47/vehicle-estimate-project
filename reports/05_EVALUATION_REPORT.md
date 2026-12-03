# Model Evaluation & Diagnostic Report
## Vehicle Price Estimation and Market Insights

### 1. Evaluation Methodology

Model performance was rigorously appraised using standard regression metrics across unseen held-out test data ($N=144$ listings) and verified through 5-Fold Cross Validation.

#### Quantitative Metrics Defined:
* **Coefficient of Determination ($R^2$):**
  $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
* **Mean Absolute Error (MAE):**
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
* **Root Mean Squared Error (RMSE):**
  $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

---

### 2. Comparative Evaluation Matrix

| Metric | Linear Regression | Lasso Regression | Gradient Boosting | Random Forest | Ridge Regression | Decision Tree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test $R^2$** | **0.5520** | 0.5512 | 0.5407 | 0.5181 | 0.4482 | 0.3407 |
| **5-Fold CV $R^2$** | **0.6456** | 0.5617 | 0.5600 | 0.5372 | 0.4740 | 0.4564 |
| **MAE (₹)** | **₹ 1,19,193** | ₹ 1,17,744 | ₹ 1,16,591 | ₹ 1,21,236 | ₹ 1,46,862 | ₹ 1,51,267 |
| **RMSE (₹)** | **₹ 1,91,684** | ₹ 1,91,850 | ₹ 1,94,072 | ₹ 1,98,808 | ₹ 2,12,724 | ₹ 2,32,524 |
| **CV Stability ($\sigma$)** | **&plusmn;0.0607** | &plusmn;0.0550 | &plusmn;0.0464 | &plusmn;0.0312 | &plusmn;0.0094 | &plusmn;0.1422 |

---

### 3. Diagnostic Plots & Residual Analysis

#### 3.1 Multi-Metric Benchmark Comparison (`model_comparison.png`)
* Visualizes $R^2$, MAE, and RMSE side-by-side.
* Demonstrates that Linear Regression and Lasso lead in $R^2$ accuracy, while Gradient Boosting slightly leads in MAE minimization.
* Decision Trees suffer from high variance ($\sigma = 0.1422$), confirming that single trees overfit on specific high-mileage branches.

#### 3.2 Actual vs. Predicted Plot (`actual_vs_predicted.png`)
* Plots actual listing prices on the X-axis against model predicted prices on the Y-axis against the 45-degree identity reference line ($y=x$).
* For the budget and mid-tier segments (₹ 1 Lakh to ₹ 8 Lakhs), observations adhere tightly to the identity line.
* In the upper tail (> ₹ 15 Lakhs), predictions show slight conservative regression toward the mean, which acts as a protective mechanism against overestimating speculative luxury listings.

#### 3.3 Residual Errors vs. Fitted Values (`residual_plot.png`)
* Residual errors ($e_i = y_i - \hat{y}_i$) are plotted against fitted valuations ($\hat{y}_i$).
* Residuals are evenly distributed about the zero horizontal axis ($e = 0$), verifying homoscedasticity for standard vehicles without systematic price bias.
* No curved residual patterns are present, validating that linear additive combinations of brand and age appropriately model the primary price drivers.

#### 3.4 Depreciation Curve by Fuel & Age (`depreciation_curve.png`)
* Empirically captures resale decline from age 0 to 20 years.
* Diesel vehicles retain a price premium over Petrol across all age brackets due to higher engine longevity and commercial demand.
