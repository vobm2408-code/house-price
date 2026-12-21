import argparse
import joblib
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="/home/chomesh/.jenkins/workspace/predict_price/data/input.csv")
parser.add_argument("--output", default="home/chomesh/data/predictions.csv")
parser.add_argument("--model", default="models/model.joblib")
args = parser.parse_args()

bundle = joblib.load(args.model)
df = pd.read_csv(args.input)
df["predicted_price"] = bundle["model"].predict(df[bundle["features"]]).round(0)
df.to_csv(args.output, index=False)
print(df.to_string(index=False))
