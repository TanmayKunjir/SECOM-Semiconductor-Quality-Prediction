# SECOM Semiconductor Manufacturing Quality Prediction

Machine learning-based predictive analytics for semiconductor manufacturing quality.

## Project objective

Predict PASS or FAIL outcomes using historical semiconductor manufacturing measurements.

## Dataset

UCI SECOM Semiconductor Manufacturing Dataset.

- 1,567 observations
- 590 original measurement features
- 1,463 PASS observations
- 104 FAIL observations

## Machine learning models

- Logistic Regression (Logit)
- Random Forest
- XGBoost

## Final prediction model

Tuned Random Forest classifier.

- Selected threshold: 0.08
- Retained measurement features: 450

## Final held-out test results

| Metric | Result |
|---|---:|
| Accuracy | 70.70% |
| Precision | 16.19% |
| Recall | 80.95% |
| F1-score | 26.98% |
| Balanced Accuracy | 75.46% |
| ROC-AUC | 0.8123 |
| Average Precision | 0.2509 |

## Confusion matrix

| Actual | Predicted PASS | Predicted FAIL |
|---|---:|---:|
| PASS | 205 | 88 |
| FAIL | 4 | 17 |

## Running the application

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

Upload a CSV containing the original 590 measurement columns to generate predictions.

## Technology

Python, Pandas, NumPy, Scikit-learn and Streamlit.

## Limitations

This is an academic predictive screening prototype using historical benchmark data.
Predictions should support further quality inspection, not automatic product rejection.

The failure probabilities are model-generated scores and should not be interpreted
as calibrated real-world failure probabilities.
