import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def build_sequences(data: np.ndarray, lookback: int = 60):
    """Create sliding window sequences for LSTM training."""
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i, 0])  # predicting Close (index 0)
    return np.array(X), np.array(y)


def build_lstm(input_shape: tuple) -> tf.keras.Model:
    """Build a 2-layer LSTM with batch norm and dropout."""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber")
    return model


def train_lstm(X_train, y_train, X_val, y_val):
    """Train LSTM with early stopping and LR reduction."""
    model = build_lstm((X_train.shape[1], X_train.shape[2]))
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True),
        ReduceLROnPlateau(factor=0.5, patience=5),
    ]
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100, batch_size=32,
        callbacks=callbacks, verbose=1,
    )
    return model
