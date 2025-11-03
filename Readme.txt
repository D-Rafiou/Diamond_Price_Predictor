# Diamond Price Prediction

Regression model predicting diamond prices with 86% accuracy using XGBoost and advanced feature engineering.

## Problem

Diamond pricing requires:
- Accurate valuation based on physical characteristics
- Handling non-linear relationships (carat has exponential effect)
- Feature engineering from dimensions (x, y, z)
- Interpreting ordinal quality attributes (cut, color, clarity)

## Solution

XGBoost regressor with custom preprocessing pipeline, log transformations for skewed features, and one-hot encoding for categorical attributes.

## Results

**Test Set Performance:**
- RMSE: $552.31
- Mean Percentage Error: 14.0%
- 95% Confidence Interval: 13.4% - 14.6%
- R² Score: 0.98

**Model Comparison:**
- Linear Regression: 25% error (underfitting)
- Decision Tree: 8% CV error (overfitting)
- Random Forest: 6% CV error
- **XGBoost: 6% CV error, 14% test error** (best generalization)

## Technical Approach

**Pipeline:**
1. Feature Engineering: Created x×y interaction feature (improved correlation)
2. Stratified Sampling: By carat categories to preserve price distribution
3. Preprocessing: Log transform skewed features (carat, dimensions), standard scaling
4. Model Selection: Compared Linear, Tree, Forest, XGBoost
5. Hyperparameter Tuning: RandomizedSearchCV with 40 iterations
6. Statistical Validation: Bootstrap confidence intervals

**Key Features:**
- Carat (0.92 correlation) - dominant predictor
- Dimensions (x, y, z) - physical size
- x×y interaction - surface area proxy
- Cut quality (Fair → Ideal)
- Color grade (D → J)
- Clarity (IF → I1)

**Preprocessing Strategy:**
- Custom ratio_pipeline for x×y feature
- Log transformation for right-skewed features
- One-hot encoding for categorical attributes
- Standard scaling for all numerical features

## Installation
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy joblib
```

## Usage
```python
import joblib
import pandas as pd

# Load model
model = joblib.load('Diamond_Price_Predictor.joblib')

# Predict price
diamond = pd.DataFrame({
    'carat': [1.0],
    'cut': ['Ideal'],
    'color': ['E'],
    'clarity': ['VS1'],
    'depth': [61.5],
    'table': [55.0],
    'x': [6.43],
    'y': [6.47],
    'z': [3.97]
})

predicted_price = model.predict(diamond)
print(f"Predicted price: ${predicted_price[0]:.2f}")
```

## Model Architecture
```
Raw Diamond Data (50K samples, 10 features)
    ↓
Feature Engineering (x×y interaction)
    ↓
Stratified Split by Carat (80/20 train/test)
    ↓
Preprocessing Pipeline:
  • Log transform: carat, dimensions
  • One-hot encode: cut, color, clarity
  • Standard scaling: all numerics
    ↓
XGBoost Regressor:
  • n_estimators: 600
  • learning_rate: 0.05
  • max_depth: 6
  • subsample: 0.8
    ↓
Price Prediction ($326 - $18,823)
```

## Feature Importance

**Top Predictors:**
1. Carat (0.921 correlation) - 70% of variance
2. x, y, z dimensions (0.88+ correlation)
3. x×y interaction (0.901 correlation)
4. Clarity grade
5. Color grade

**Insights:**
- Carat dominates pricing (exponential relationship)
- Physical dimensions highly correlated with carat
- Cut quality has surprisingly weak direct correlation
- Color and clarity have moderate impact

## Dataset

- Source: Classic diamond pricing dataset
- Samples: 50,000 diamonds
- Features: 4 categorical (cut, color, clarity, price) + 6 numerical
- Price range: $326 - $18,823
- No missing values, removed duplicates

## Performance Analysis

**Residual Analysis:**
- Residuals centered around zero
- Slight heteroscedasticity at high prices
- Model underestimates extremely large/expensive diamonds

**Generalization:**
- 8% error on training set
- 14% test error (some overfitting detected)
- Bootstrap CI confirms stable predictions

**Why Test Error Higher:**
- XGBoost slightly overfit training data
- Test set may have different carat distribution
- Acceptable tradeoff for better training performance

## Project Structure
```
diamond-price-prediction/
├── datasets/
│   └── diamonds.csv
├── Diamond_Price.ipynb
├── Diamond_Price_Predictor.joblib
├── requirements.txt
└── README.md
```

## Future Work

- Address overfitting (more regularization)
- Try neural networks for non-linear relationships
- Real-time pricing API
- Market trend adjustment

## Technologies

Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn, scipy

## Contact

**Rafiou Diallo**  
rafioudiallo03@gmail.com  
[GitHub](https://github.com/D-Rafiou)
[LinkedIn](https://www.linkedin.com/in/rafiou-diallo-004522260/)