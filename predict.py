import pandas as pd
import joblib
import sys

def predict_price(commodity, market, date, state=None, district=None):
    # Load trained model
    model = joblib.load("price_predictor.pkl")

    # Prepare input features
    date = pd.to_datetime(date, errors="coerce")
    if date is pd.NaT:
        raise ValueError("❌ Invalid date format. Use YYYY-MM-DD.")

    features = {
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "state": state if state else "",
        "district": district if district else "",
        "market": market,
        "commodity": commodity
    }

    # Convert into DataFrame
    X = pd.DataFrame([features])

    # Align columns with training data
    X = pd.get_dummies(X, drop_first=True)
    model_features = model.feature_names_in_

    for col in model_features:
        if col not in X.columns:
            X[col] = 0
    X = X[model_features]

    # Make prediction
    prediction = model.predict(X)[0]
    return prediction


if __name__ == "__main__":
    # Example usage from command line:
    # python predict.py Tomato Bangalore 2025-09-20
    if len(sys.argv) < 4:
        print(" Usage: python predict.py <Commodity> <Market> <Date YYYY-MM-DD>")
        sys.exit(1)

    commodity = sys.argv[1]
    market = sys.argv[2]
    date = sys.argv[3]

    predicted_price = predict_price(commodity, market, date)
    print(f"📈 Predicted price for {commodity} in {market} on {date}: {predicted_price:.2f}")
