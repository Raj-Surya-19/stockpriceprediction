# stock_price_prediction.py
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ----------------------------
# 1. SETUP DIRECTORIES
# ----------------------------
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ----------------------------
# 2. CONVERT XLS TO CSV (NO CLOUDCONVERT NEEDED)
# ----------------------------
xls_path = "data/raw/stock_data.xls"
csv_path = "data/processed/stock_data.csv"

if not os.path.exists(xls_path):
    print(f"❌ Error: Place your stock data in '{xls_path}'")
    print("💡 Download from Yahoo Finance, save as Excel 97-2003 Workbook (.xls)")
    exit(1)

try:
    # Read .xls using pandas (requires xlrd for .xls)
    df_raw = pd.read_excel(xls_path)
    df_raw.to_csv(csv_path, index=False)
    print("✅ Converted .xls to .csv")
except Exception as e:
    print(f"❌ Failed to read .xls file: {e}")
    print("💡 Install xlrd: pip install xlrd")
    exit(1)

# ----------------------------
# 3. LOAD AND VALIDATE DATA
# ----------------------------
df = pd.read_csv(csv_path)
required_cols = {'Date', 'Open', 'High', 'Low', 'Close', 'Volume'}
if not required_cols.issubset(df.columns):
    print(f"❌ CSV must contain columns: {required_cols}")
    exit(1)

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)
print(f"✅ Loaded {len(df)} rows of stock data")

# ----------------------------
# 4. PREPROCESSING
# ----------------------------
data = df[['Close']].values.astype('float32')
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Save scaler for later use
np.save("models/scaler_min.npy", scaler.min_)
np.save("models/scaler_scale.npy", scaler.scale_)

# Create sequences (60 days -> predict day 61)
def create_sequences(data, seq_len=60):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, seq_len=60)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

# Train-test split (80-20)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"✅ Prepared sequences: {X.shape}")

# ----------------------------
# 5. BUILD AND TRAIN LSTM MODEL
# ----------------------------
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

print("⏳ Training model...")
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=10,
    validation_data=(X_test, y_test),
    verbose=1
)

# ----------------------------
# 6. PREDICT AND EVALUATE
# ----------------------------
predictions = model.predict(X_test)

# Inverse scaling
min_val = np.load("models/scaler_min.npy")
scale_val = np.load("models/scaler_scale.npy")
predictions = predictions.flatten() * scale_val[0] + min_val[0]
y_test_actual = y_test * scale_val[0] + min_val[0]

rmse = np.sqrt(mean_squared_error(y_test_actual, predictions))
print(f"✅ Test RMSE: {rmse:.4f}")

# Plot
plt.figure(figsize=(12, 6))
plt.plot(y_test_actual, label='Actual', color='blue')
plt.plot(predictions, label='Predicted', color='red', linestyle='--')
plt.title('Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.savefig("reports/prediction.png")
plt.close()

# ----------------------------
# 7. SAVE OUTPUTS
# ----------------------------
model.save("models/saved_model.pkl")  # Keras saves in HDF5 format

with open("reports/results.md", "w") as f:
    f.write("# Stock Price Prediction Results\n\n")
    f.write(f"- **RMSE**: {rmse:.4f}\n")
    f.write(f"- **Data Period**: {df['Date'].min().date()} to {df['Date'].max().date()}\n")
    f.write("- **Model**: LSTM (2 layers)\n")
    f.write("- **Plot**: See `prediction.png`\n")

print("✅ All outputs saved!")
print("\n📁 Files generated:")
print("   - models/saved_model.pkl")
print("   - models/scaler_*.npy")
print("   - reports/results.md")
print("   - reports/prediction.png")