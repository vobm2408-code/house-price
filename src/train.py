import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA = "data/train/housing.csv"
FEATURES = ["sqft", "bedrooms", "bathrooms", "age_years", "location_score"]

df = pd.read_csv(DATA)
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["price"], test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

pred = model.predict(X_test)
metrics = {"mae": float(mean_absolute_error(y_test, pred)),
           "r2": float(r2_score(y_test, pred))}

joblib.dump({"model": model, "features": FEATURES}, "models/model.joblib")
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("Training complete:", metrics)
