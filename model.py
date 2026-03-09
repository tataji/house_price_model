"""
model.py — ML model training, evaluation & prediction
======================================================
Responsible for:
  - Training Linear Regression, Random Forest, Gradient Boosting
  - Computing evaluation metrics (MAE, RMSE, R²)
  - Exposing a single predict() interface
  - Building the scatter/residual DataFrame used by charts
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data import FEATURES, generate_data


# ─── Types ─────────────────────────────────────────────────────────────────────

@dataclass
class ModelMetrics:
    name:  str
    mae:   float
    rmse:  float
    r2:    float
    color: str


@dataclass
class TrainedModels:
    lr:          LinearRegression
    rf:          RandomForestRegressor
    gbr:         GradientBoostingRegressor
    scaler:      StandardScaler
    metrics:     dict[str, ModelMetrics]
    feature_importance: pd.Series           # indexed by feature name
    eval_df:     pd.DataFrame               # actual + all model predictions on test set


# ─── Constants ─────────────────────────────────────────────────────────────────

MODEL_COLORS: dict[str, str] = {
    "Linear Regression": "#3b82f6",
    "Random Forest":     "#06b6d4",
    "Gradient Boosting": "#8b5cf6",
}

MODEL_DESCRIPTIONS: dict[str, str] = {
    "Linear Regression": "Baseline linear model with feature scaling",
    "Random Forest":     "Ensemble of 100 decision trees",
    "Gradient Boosting": "Boosted trees, 150 iterations",
}


# ─── Training ──────────────────────────────────────────────────────────────────

def train_models(n_samples: int = 2000, test_size: float = 0.2, seed: int = 42) -> TrainedModels:
    """
    Generate data, train all three models, and return a TrainedModels bundle.

    Parameters
    ----------
    n_samples : rows to generate
    test_size : fraction held out for evaluation
    seed      : random seed

    Returns
    -------
    TrainedModels dataclass
    """
    df = generate_data(n=n_samples, seed=seed)
    X, y = df[FEATURES], df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    # Scale for linear model only
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Fit ──
    lr  = LinearRegression().fit(X_train_sc, y_train)
    rf  = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1).fit(X_train, y_train)
    gbr = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=seed).fit(X_train, y_train)

    # ── Metrics ──
    def _metrics(model, Xte, name: str) -> ModelMetrics:
        preds = model.predict(Xte)
        return ModelMetrics(
            name=name,
            mae=round(float(mean_absolute_error(y_test, preds))),
            rmse=round(float(np.sqrt(mean_squared_error(y_test, preds)))),
            r2=round(float(r2_score(y_test, preds)), 4),
            color=MODEL_COLORS[name],
        )

    metrics = {
        "Linear Regression": _metrics(lr,  X_test_sc, "Linear Regression"),
        "Random Forest":     _metrics(rf,  X_test,    "Random Forest"),
        "Gradient Boosting": _metrics(gbr, X_test,    "Gradient Boosting"),
    }

    # ── Feature importance (GBR) ──
    fi = pd.Series(gbr.feature_importances_, index=FEATURES).sort_values(ascending=False)

    # ── Eval DataFrame ──
    eval_df = X_test.copy().reset_index(drop=True)
    eval_df["actual"]   = y_test.values
    eval_df["lr_pred"]  = lr.predict(X_test_sc)
    eval_df["rf_pred"]  = rf.predict(X_test)
    eval_df["gbr_pred"] = gbr.predict(X_test)

    return TrainedModels(
        lr=lr, rf=rf, gbr=gbr,
        scaler=scaler,
        metrics=metrics,
        feature_importance=fi,
        eval_df=eval_df,
    )


# ─── Prediction ────────────────────────────────────────────────────────────────

def predict(
    trained: TrainedModels,
    house: dict,
    model_name: str,
) -> float:
    """
    Predict the price for a single property.

    Parameters
    ----------
    trained    : TrainedModels bundle from train_models()
    house      : dict with keys matching FEATURES
    model_name : one of 'Linear Regression', 'Random Forest', 'Gradient Boosting'

    Returns
    -------
    Predicted price as a float, clipped to [50_000, 2_000_000]
    """
    row = np.array([[house[f] for f in FEATURES]])

    if model_name == "Linear Regression":
        price = trained.lr.predict(trained.scaler.transform(row))[0]
    elif model_name == "Random Forest":
        price = trained.rf.predict(row)[0]
    elif model_name == "Gradient Boosting":
        price = trained.gbr.predict(row)[0]
    else:
        raise ValueError(f"Unknown model: {model_name!r}")

    return float(np.clip(price, 50_000, 2_000_000))


# ─── Eval helpers ──────────────────────────────────────────────────────────────

PRED_COL_MAP: dict[str, str] = {
    "Linear Regression": "lr_pred",
    "Random Forest":     "rf_pred",
    "Gradient Boosting": "gbr_pred",
}


def get_residuals(eval_df: pd.DataFrame, model_name: str) -> pd.Series:
    """Return residual series (actual − predicted) for a given model."""
    col = PRED_COL_MAP[model_name]
    return eval_df["actual"] - eval_df[col]


def get_scatter_sample(
    eval_df: pd.DataFrame,
    model_name: str,
    n: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Return a random sample of (actual, predicted) rows for a scatter plot.
    """
    col = PRED_COL_MAP[model_name]
    sample = eval_df.sample(min(n, len(eval_df)), random_state=seed)
    return sample[["actual", col]].rename(columns={col: "predicted"}).reset_index(drop=True)
