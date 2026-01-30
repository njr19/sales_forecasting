import pandas as pd
import joblib

# Load model + data
model = joblib.load("models/sales_model.pkl")

df = pd.read_csv("sales_features.csv")
df["date"] = pd.to_datetime(df["date"])

features = [
    "promo", "holiday",
    "year", "month", "day", "day_of_week", "is_weekend",
    "lag_1", "lag_7",
    "rolling_mean_7"
]

def predict_sales(store_id, item_id, date_str, promo=0, holiday=0):
    future_date = pd.to_datetime(date_str)

    temp = df[(df["store_id"] == store_id) & (df["item_id"] == item_id)].sort_values("date")

    if temp.empty:
        return None

    last_row = temp.iloc[-1]

    row = {
        "promo": promo,
        "holiday": holiday,
        "year": future_date.year,
        "month": future_date.month,
        "day": future_date.day,
        "day_of_week": future_date.dayofweek,
        "is_weekend": int(future_date.dayofweek >= 5),
        "lag_1": last_row["sales"],
        "lag_7": last_row["lag_7"],
        "rolling_mean_7": last_row["rolling_mean_7"],
    }

    X = pd.DataFrame([row])[features]
    pred = model.predict(X)[0]
    return round(float(pred), 2)

if __name__ == "__main__":
    result = predict_sales("S01", "I001", "2024-01-05", promo=1, holiday=0)
    print(" Predicted Sales:", result)
