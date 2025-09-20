import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from datetime import datetime

# Load dataset
df = pd.read_csv("market_prices.csv")

# Clean column names (if needed)
df.columns = [c.strip() for c in df.columns]

# Drop missing values for simplicity
df = df.dropna(subset=["Commodity", "Market", "Arrival_Date", "Modal_x0020_Price"])

# Convert date
df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], errors="coerce")
df["DayOfYear"] = df["Arrival_Date"].dt.dayofyear

# Encode categorical features
le_commodity = LabelEncoder()
le_market = LabelEncoder()

df["Commodity_enc"] = le_commodity.fit_transform(df["Commodity"])
df["Market_enc"] = le_market.fit_transform(df["Market"])

# Features & target
X = df[["Commodity_enc", "Market_enc", "DayOfYear"]]
y = df["Modal_x0020_Price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and encoders
with open("price_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("commodity_encoder.pkl", "wb") as f:
    pickle.dump(le_commodity, f)

with open("market_encoder.pkl", "wb") as f:
    pickle.dump(le_market, f)

print("✅ Model trained and saved as price_model.pkl")
