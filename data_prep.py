import pandas as pd

def load_data(path):
    df = pd.read_csv(path, parse_dates=['Arrival_Date'], dayfirst=True)

    # Normalize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace("_x0020_", "_", regex=False)  # fix weird encoding
    )

    # Rename arrival_date → date
    if 'arrival_date' in df.columns:
        df = df.rename(columns={'arrival_date': 'date'})

    return df


def filter_series(df, commodity, market):
    # Ensure columns exist
    required = ['commodity', 'market', 'date', 'modal_price']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"❌ Column '{col}' not found. Available: {list(df.columns)}")

    # Filter
    s = df[
        (df['commodity'].str.lower() == commodity.lower()) &
        (df['market'].str.lower() == market.lower())
    ]

    if s.empty:
        raise ValueError(
            f"❌ No data found for commodity='{commodity}' and market='{market}'.\n"
            f"Available commodities: {df['commodity'].unique()[:10]}\n"
            f"Available markets: {df['market'].unique()[:10]}"
        )

    # Keep only date + price
    s = s[['date', 'modal_price']].dropna().set_index('date').asfreq('D')

    return s


def prepare_for_training(path, commodity, market):
    df = load_data(path)
    s = filter_series(df, commodity, market)

    # Feature engineering
    X = pd.DataFrame({
        'dayofweek': s.index.dayofweek,
        'month': s.index.month,
        'lag1': s['modal_price'].shift(1),
        'lag7': s['modal_price'].shift(7),
    })
    y = s['modal_price']

    data = pd.concat([X, y], axis=1).dropna()

    return data.drop(columns=['modal_price']), data['modal_price'], s
