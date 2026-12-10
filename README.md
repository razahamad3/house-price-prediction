# House Price Prediction 🏠

A machine learning regression project that estimates house prices from property features such as size, number of rooms, location quality, and age.

## Problem

Accurate price estimation helps buyers, sellers, and agents make better decisions. This project builds and compares two regression models that predict a house's price from a small set of interpretable features.

## Approach

1. **Data generation** — a realistic synthetic housing dataset is generated locally with NumPy (fixed seed, fully reproducible, no downloads). Prices are driven mainly by size and location, with age-based depreciation and realistic noise.
2. **Modeling** — two regressors are compared:
   - Linear Regression (interpretable baseline)
   - Random Forest Regressor (300 trees, captures non-linear effects)
3. **Evaluation** — 80/20 train/test split; MAE, RMSE, and R² are reported, and an actual-vs-predicted scatter plot is produced for the best model.

## Dataset

Synthetic dataset of **1,500 houses** (median price ≈ $445,310) with features:

| Feature | Description |
|---|---|
| `size_sqft` | Living area in square feet |
| `bedrooms` / `bathrooms` | Number of rooms |
| `location_score` | Location quality from 1 (poor) to 10 (prime) |
| `age_years` | Age of the property |
| `garage_spaces` | Number of garage spaces |
| `price` | Target — sale price in USD |

## Results

Results from running `train.py` (saved to `results/metrics.json`):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression** | **$35,059.52** | **$47,745.84** | **0.9053** |
| Random Forest | $38,787.60 | $51,529.28 | 0.8897 |

Linear Regression achieved the best scores, explaining about **90.5%** of the variance in prices, with an average absolute error of roughly **$35k**. This makes sense here because the underlying price relationship is mostly linear — a good reminder that simpler models often win when the data supports them.

![Actual vs Predicted](results/actual_vs_predicted.png)

## How to Run

```bash
# 1. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate
python train.py
```

Outputs are written to `results/metrics.json` and `results/actual_vs_predicted.png`.

## Project Structure

```
house-price-prediction/
├── train.py              # Dataset generation, training, evaluation
├── requirements.txt
├── results/
│   ├── metrics.json               # MAE / RMSE / R² for both models
│   └── actual_vs_predicted.png    # Scatter plot for the best model
├── LICENSE
└── README.md
```

## Future Improvements

- Add polynomial/interaction features and compare against the plain linear model
- Tune the Random Forest with cross-validated grid search
- Try gradient boosting regressors
- Validate on a real dataset (e.g., California housing) and compare performance
- Wrap the model in a small prediction API or Streamlit app

## License

MIT — see [LICENSE](LICENSE).
