import xgboost as xgb
import numpy as np
from sklearn.model_selection import GridSearchCV


def train_xgboost(X_features: np.ndarray, residuals: np.ndarray):
    """Train XGBoost on LSTM residuals + technical features.
    Uses histogram-based tree method for fast CPU training.
    """
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.15],
        "subsample": [0.8, 1.0],
    }
    xgb_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
    )
    search = GridSearchCV(
        xgb_model, param_grid, cv=3,
        scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    search.fit(X_features, residuals)
    print(f"Best params: {search.best_params_}")
    return search.best_estimator_
