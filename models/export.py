import tf2onnx
import onnx
import xgboost as xgb
import joblib


def export_lstm_to_onnx(keras_model, input_shape, path="artifacts/lstm.onnx"):
    """Export trained Keras LSTM to ONNX format."""
    import tensorflow as tf
    spec = (tf.TensorSpec(input_shape, tf.float32, name="input"),)
    _, _ = tf2onnx.convert.from_keras(
        keras_model, input_signature=spec, output_path=path,
    )
    print(f"LSTM exported -> {path}")


def export_xgb(xgb_model, path="artifacts/xgb_residuals.json"):
    """Export trained XGBoost model to JSON (portable, safe)."""
    xgb_model.save_model(path)
    print(f"XGBoost exported -> {path}")


def export_scaler(scaler, path="artifacts/scaler.joblib"):
    """Export MinMaxScaler for inference-time preprocessing."""
    joblib.dump(scaler, path)
    print(f"Scaler exported -> {path}")
