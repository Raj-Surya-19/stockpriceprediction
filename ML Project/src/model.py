# src/model.py
import os
import sys
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Fix import: add src/ to path so 'import utils' works
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils  # ← absolute import

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    X_path = os.path.join(PROJECT_ROOT, "data", "processed", "X.npy")
    y_path = os.path.join(PROJECT_ROOT, "data", "processed", "y.npy")

    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print("❌ ERROR: Run preprocessing first!")
        print("👉 Run: python src/data_preprocessing.py")
        return

    X = np.load(X_path)
    y = np.load(y_path)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')

    print("⏳ Training...")
    model.fit(X_train, y_train, batch_size=32, epochs=10, validation_data=(X_test, y_test), verbose=1)

    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    model.save(os.path.join(models_dir, "saved_model.pkl"))

    predictions = model.predict(X_test)

    min_val = np.load(os.path.join(models_dir, "scaler_min.npy"))
    scale_val = np.load(os.path.join(models_dir, "scaler_scale.npy"))
    predictions = predictions.flatten() * scale_val[0] + min_val[0]
    y_test_actual = y_test * scale_val[0] + min_val[0]

    rmse = utils.calculate_rmse(y_test_actual, predictions)
    utils.plot_predictions(y_test_actual, predictions, os.path.join(PROJECT_ROOT, "reports", "prediction.png"))

    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "results.md"), "w") as f:
        f.write(f"# Results\n- **RMSE**: {rmse:.4f}\n")

    print(f"✅ Done! RMSE: {rmse:.4f}")

if __name__ == "__main__":
    main()