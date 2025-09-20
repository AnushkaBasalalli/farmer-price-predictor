from flask import Flask, request, render_template
import pickle
import pandas as pd

# Load model and encoders
model = pickle.load(open("price_model.pkl", "rb"))
commodity_encoder = pickle.load(open("commodity_encoder.pkl", "rb"))
market_encoder = pickle.load(open("market_encoder.pkl", "rb"))

# Get available dropdowns
commodities = sorted(commodity_encoder.classes_)
markets = sorted(market_encoder.classes_)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html", commodities=commodities, markets=markets)

@app.route("/predict", methods=["POST"])
def predict():
    commodity = request.form["commodity"].strip().title()
    market = request.form["market"].strip().title()
    date = request.form["date"]

    try:
        day_of_year = pd.to_datetime(date).dayofyear

        # Encode inputs
        commodity_enc = commodity_encoder.transform([commodity])[0]
        market_enc = market_encoder.transform([market])[0]

        # Predict
        X = [[commodity_enc, market_enc, day_of_year]]
        y_pred = model.predict(X)[0]

        result = f"✅ Predicted Price for {commodity} in {market} on {date}: ₹{y_pred:.2f}"

    except Exception as e:
        result = f"❌ Error: {str(e)}"

    return render_template("index.html", commodities=commodities, markets=markets, prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
