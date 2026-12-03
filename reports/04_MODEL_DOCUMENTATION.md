# Model Documentation & Selection Rationale
## Vehicle Price Estimation and Market Insights

### 1. Evaluated Regression Algorithms

Six diverse regression architectures spanning linear models, regularized regression, rule-based decision trees, and ensemble methods were developed and benchmarked:

```
1. Linear Regression (Ordinary Least Squares Baseline)
2. Ridge Regression (L2 Regularization)
3. Lasso Regression (L1 Regularization)
4. Decision Tree Regressor (Non-Linear Tree Partitioning)
5. Random Forest Regressor (Ensemble Bagging)
6. Gradient Boosting Regressor (Ensemble Sequential Boosting)
```

---

### 2. Algorithmic Formulation & Mathematical Basis

#### 2.1 Linear Regression (OLS)
* **Equation:**
  $$\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j X_j$$
* Minimizes the residual sum of squares:
  $$\min_{\beta} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
* Provides transparent additive coefficient weighting for brand premiums, depreciation rate per year, and fuel premiums.

#### 2.2 Ridge Regression
* Minimizes OLS error with an $L_2$ penalty:
  $$\min_{\beta} \left[ \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \beta_j^2 \right]$$
* Hyperparameter: $\alpha = 10.0$. Shrinks correlated coefficients stemming from high-dimensional one-hot encoded categories.

#### 2.3 Lasso Regression
* Minimizes OLS error with an $L_1$ penalty:
  $$\min_{\beta} \left[ \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |\beta_j| \right]$$
* Hyperparameter: $\alpha = 100.0, \text{max\_iter} = 2000$. Performs intrinsic feature sparsity selection.

#### 2.4 Decision Tree Regressor
* Recursively partitions feature space by minimizing variance:
  $$\text{MSE} = \frac{1}{N} \sum_{i \in \text{node}} (y_i - \bar{y})^2$$
* Hyperparameters: `max_depth=12`, `min_samples_split=5`. Captures abrupt price cliffs across vehicle age categories.

#### 2.5 Random Forest Regressor
* Ensembles $B = 180$ decorrelated decision trees using bootstrap aggregating (bagging):
  $$\hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(X)$$
* Hyperparameters: `n_estimators=180`, `max_depth=16`. Significantly diminishes individual tree variance.

#### 2.6 Gradient Boosting Regressor
* Sequentially fits weak decision trees to the negative gradient (residuals) of the loss function:
  $$F_m(X) = F_{m-1}(X) + \eta \cdot h_m(X)$$
* Hyperparameters: `n_estimators=150`, `learning_rate=0.1`, `max_depth=5`.

---

### 3. Experimental Results & Performance Benchmarking

All models were evaluated on an identical held-out test split (20% of data, $N=144$ vehicles) and validated with 5-Fold Cross-Validation:

| Algorithm | Test $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | 5-Fold CV Mean $R^2$ ($\pm$ Std) | Selected Role |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | **0.5520** | **₹ 1,19,193** | **₹ 1,91,684** | **0.6456 (&plusmn;0.0607)** | **Champion Model (Deployed)** |
| **Lasso Regression** | 0.5512 | ₹ 1,17,744 | ₹ 1,91,850 | 0.5617 (&plusmn;0.0550) | Candidate |
| **Gradient Boosting** | 0.5407 | ₹ 1,16,591 | ₹ 1,94,072 | 0.5600 (&plusmn;0.0464) | Candidate |
| **Random Forest** | 0.5181 | ₹ 1,21,236 | ₹ 1,98,808 | 0.5372 (&plusmn;0.0312) | Candidate |
| **Ridge Regression** | 0.4482 | ₹ 1,46,862 | ₹ 2,12,724 | 0.4740 (&plusmn;0.0094) | Baseline |
| **Decision Tree** | 0.3407 | ₹ 1,51,267 | ₹ 2,32,524 | 0.4564 (&plusmn;0.1422) | Baseline |

---

### 4. Model Selection Rationale

1. **Superior Generalization:** Linear Regression achieved the highest cross-validation $R^2$ score ($0.6456$), confirming robust out-of-sample performance across unseen folds.
2. **Stable Error Profile:** MAE of ~₹ 1.19 Lakhs is well within acceptable variance bounds for pre-owned vehicle listing negotiations in India.
3. **Interpretability & Production Speed:** The linear pipeline computes valuations in sub-millisecond execution times without tree memory overhead, ideal for real-time web application deployment.
