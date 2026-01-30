import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

def main():
    # Load processed dataset
    df = pd.read_csv("sales_features.csv")
    df["date"] = pd.to_datetime(df["date"])

    target = "sales"
    features = [
        "promo", "holiday",
        "year", "month", "day", "day_of_week", "is_weekend",
        "lag_1", "lag_7",
        "rolling_mean_7"
    ]

    X = df[features]
    y = df[target]

    # Time-based train/test split
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print("Train size:", X_train.shape)
    print("Test size :", X_test.shape)

    # Train model
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Predict + evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("\n Model Performance")
    print("MAE :", mae)
    print("RMSE:", rmse)

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/sales_model.pkl")
    print("\n Model saved: models/sales_model.pkl")

if __name__ == "__main__":
    main()
