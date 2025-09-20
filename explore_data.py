import pandas as pd

def explore(path="data/market_prices.csv"):
    df = pd.read_csv(path)

    # Normalize names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace("_x0020_", "_", regex=False)
    )
    if "arrival_date" in df.columns:
        df = df.rename(columns={"arrival_date": "date"})

    print("✅ Data loaded")
    print(f"Total rows: {len(df)}\n")

    print("👉 Top 10 commodities:")
    print(df['commodity'].dropna().unique()[:10], "\n")

    print("👉 Top 10 markets:")
    print(df['market'].dropna().unique()[:10], "\n")

    # Show counts for each commodity
    print("👉 Commodity counts:")
    print(df['commodity'].value_counts().head(15), "\n")

    # Show counts for each market
    print("👉 Market counts:")
    print(df['market'].value_counts().head(15), "\n")

if __name__ == "__main__":
    explore()
