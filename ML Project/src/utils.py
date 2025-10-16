# src/utils.py
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import numpy as np
import os

def plot_predictions(actual, predicted, save_path):
    plt.figure(figsize=(12, 6))
    plt.plot(actual, label="Actual Price", color='blue')
    plt.plot(predicted, label="Predicted Price", color='red', linestyle='--')
    plt.title("Stock Price Prediction")
    plt.xlabel("Time")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def calculate_rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))