"""Generates a synthetic house price dataset (for demo purposes only)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "sqft": rng.integers(500, 4000, n),
    "bedrooms": rng.integers(1, 6, n),
    "bathrooms": rng.integers(1, 4, n),
    "age_years": rng.integers(0, 60, n),
    "location_score": rng.uniform(1, 10, n).round(2),
})
df["price"] = (
    df.sqft * 120 + df.bedrooms * 8000 + df.bathrooms * 12000
    - df.age_years * 900 + df.location_score * 15000
    + rng.normal(0, 15000, n)
).round(0)
df.to_csv("data/train/housing.csv", index=False)
df.drop(columns="price").head(5).to_csv("data/predict/input.csv", index=False)
print("Sample data written.")
