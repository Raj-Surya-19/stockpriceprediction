def main():
    csv_path = os.path.join(PROJECT_ROOT, "data", "processed", "stock_data.csv")
    
    if not os.path.exists(csv_path):
        print("❌ ERROR: stock_data.csv not found!")
        print(f"👉 Please place your CSV at: {csv_path}")
        print("💡 Steps:")
        print("   1. Download stock data as .xls (e.g., from Yahoo Finance)")
        print("   2. Convert at https://cloudconvert.com/xls-to-csv")
        print("   3. Save as 'data/processed/stock_data.csv'")
        return

    df = pd.read_csv(csv_path)
    if 'Close' not in df.columns:
        raise ValueError("CSV must contain 'Close' column.")
    
    if len(df) < 61:
        raise ValueError(f"Dataset too small! Need at least 61 rows for 60-day sequences. "
                         f"Current rows: {len(df)}")

    data = df[['Close']].values.astype('float32')
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    models_dir = os.path.join(PROJECT_ROOT, "models")
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    np.save(os.path.join(models_dir, "scaler_min.npy"), scaler.min_)
    np.save(os.path.join(models_dir, "scaler_scale.npy"), scaler.scale_)

    X, y = [], []
    seq_len = 60
    for i in range(seq_len, len(scaled_data)):
        X.append(scaled_data[i - seq_len:i, 0])
        y.append(scaled_data[i, 0])
    
    if len(X) == 0:
        raise ValueError("No sequences created. Ensure your dataset has >60 rows.")

    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))  # Now safe!

    np.save(os.path.join(processed_dir, "X.npy"), X)
    np.save(os.path.join(processed_dir, "y.npy"), y)
    print(f"✅ Preprocessing done! Generated {X.shape[0]} sequences.")