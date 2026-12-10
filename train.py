"""
House Price Prediction
----------------------
Generates a realistic synthetic housing dataset and compares two regression
models (Linear Regression vs Random Forest) to estimate house prices.

Fully offline: the dataset is generated locally with NumPy (fixed seed).
Outputs:
    - results/metrics.json              (MAE / RMSE / R^2 for both models)
    - results/actual_vs_predicted.png   (scatter plot for the best model)

Run:
    python train.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------------------
# 1. Synthetic dataset
# ---------------------------------------------------------------------------
def generate_dataset(n_samples: int = 1500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a realistic synthetic house dataset."""
    rng = np.random.default_rng(seed)

    size_sqft = np.round(rng.normal(1800, 650, size=n_samples).clip(450, 4500))
    bedrooms = np.clip(np.round(size_sqft / 550 + rng.normal(0, 0.7, n_samples)), 1, 7).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.7 + rng.normal(0, 0.5, n_samples)), 1, 5).astype(int)
    location_score = np.round(rng.uniform(1, 10, size=n_samples), 1)  # 1 = poor, 10 = prime
    age_years = np.round(rng.uniform(0, 60, size=n_samples)).astype(int)
    garage_spaces = np.clip(np.round(rng.normal(1.6, 0.9, size=n_samples)), 0, 4).astype(int)

    # Ground-truth price: size and location dominate; age depreciates value.
    price = (
        45000
        + size_sqft * 145
        + bedrooms * 9000
        + bathrooms * 12000
        + location_score * 16500
        - age_years * 1350
        + garage_spaces * 6500
        + (size_sqft * location_score) * 4.5  # size matters more in prime areas
    )
    price = price * rng.normal(1.0, 0.09, size=n_samples)  # multiplicative noise
    price = np.round(price.clip(40000, 1500000), 2)

    return pd.DataFrame(
        {
            "size_sqft": size_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "location_score": location_score,
            "age_years": age_years,
            "garage_spaces": garage_spaces,
            "price": price,
        }
    )


# ---------------------------------------------------------------------------
# 2. Train & evaluate
# ---------------------------------------------------------------------------
def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()
    print(f"Dataset: {df.shape[0]} rows | median price: ${df['price'].median():,.0f}")

    X = df.drop(columns=["price"])
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    metrics = {}
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)
        metrics[name] = {
            "mae": round(float(mae), 2),
            "rmse": round(rmse, 2),
            "r2": round(float(r2), 4),
        }

        print(f"\n=== {name} ===")
        print(f"MAE  : ${mae:,.2f}")
        print(f"RMSE : ${rmse:,.2f}")
        print(f"R^2  : {r2:.4f}")

    # Plot actual vs predicted for the best model (lowest RMSE)
    best_name = min(metrics, key=lambda k: metrics[k]["rmse"])
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, predictions[best_name], alpha=0.45, edgecolors="k", linewidths=0.3)
    lims = [y_test.min() * 0.95, y_test.max() * 1.05]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual price ($)")
    plt.ylabel("Predicted price ($)")
    plt.title(f"House Price Prediction — Actual vs Predicted ({best_name})")
    plt.legend()
    plt.tight_layout()
    plot_path = RESULTS_DIR / "actual_vs_predicted.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()

    metrics_path = RESULTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nBest model: {best_name}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved plot    -> {plot_path}")


if __name__ == "__main__":
    main()
