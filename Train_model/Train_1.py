# ============================================================
# 🚀 Train Forecast Head Optimized (Natron G9)
# ============================================================
import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, accuracy_score
import time

# === CONFIG ===
CSV_PATH = "/Users/macmini/Natron/Train_model/training_dataset_SMC.csv"
SCALER_PATH = "/Users/macmini/Natron/models/forecast_scaler_opt.pkl"
MODEL_PATH = "/Users/macmini/Natron/models/forecast_head_opt.txt"

# === FEATURES ===
FORECAST_FEATURES = [
    "EMA_20", "EMA_50", "EMA_200", "RSI",
    "MACD", "MACD_signal", "ATR14",
    "BOS_up", "BOS_down", "CHOCH_up", "CHOCH_down",
    "OB_strength_bull", "OB_strength_bear", "body_over_ATR",
    "EMA20_slope", "EMA50_slope", "trend_strength",
    "volatility_index", "momentum_bias", "trend_adj", "volatility_bin",
    "RSI_delta", "EMA_ratio", "ATR_to_body"
]

# === LOAD DATA ===
df = pd.read_csv(CSV_PATH)
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["EMA_20"], how="any").fillna(0)

# --- Label (mượt hơn, tránh nhiễu) ---
if "label_next" in df.columns:
    y = df["label_next"].astype(int)
else:
    if "close" in df.columns:
        future = df["close"].shift(-10) - df["close"]
        y = ((future / df["close"]) > 0.001).astype(int)
    else:
        raise ValueError("❌ Không có cột 'label_next' hoặc 'close' để sinh nhãn tự động.")

# --- Feature engineering bổ sung ---
df["RSI_delta"] = df["RSI"].diff().fillna(0)
df["EMA_ratio"] = (df["EMA_20"] / df["EMA_50"]).fillna(1.0)
df["ATR_to_body"] = df["ATR14"] / (df["body_over_ATR"].abs() + 1e-6)

# --- Check missing features ---
missing = [f for f in FORECAST_FEATURES if f not in df.columns]
if missing:
    raise ValueError(f"❌ Dataset thiếu {len(missing)} features: {missing}. Hãy bổ sung đủ trước khi train.")

# --- Features ---
X = df[FORECAST_FEATURES].fillna(0).astype(np.float32)

# --- Outlier filtering ---
df = df[(df["ATR14"] < df["ATR14"].quantile(0.99)) &
        (df["ATR14"] > df["ATR14"].quantile(0.01))]

# === SCALE ===
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_PATH)
print(f"✅ Saved scaler → {SCALER_PATH}")

# === SPLIT ===
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, shuffle=False)

# === TRAIN LGB HEAD (tuned params) ===
params = {
    "objective": "binary",
    "metric": ["auc", "binary_logloss"],
    "boosting_type": "gbdt",
    "learning_rate": 0.003,
    "num_leaves": 384,
    "max_depth": -1,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "lambda_l1": 1.2,
    "lambda_l2": 1.2,
    "min_data_in_leaf": 15,
    "min_gain_to_split": 0.01,
    "verbosity": -1,
    "num_threads": 4
}

train_data = lgb.Dataset(X_train, label=y_train, feature_name=FORECAST_FEATURES)
val_data   = lgb.Dataset(X_val, label=y_val, reference=train_data)

from lightgbm import early_stopping, log_evaluation

start_time = time.time()

model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, val_data],
    num_boost_round=8000,
    callbacks=[
        early_stopping(stopping_rounds=300),
        log_evaluation(period=200)
    ]
)

end_time = time.time()
elapsed = end_time - start_time

model.save_model(MODEL_PATH)
print(f"✅ Saved optimized model → {MODEL_PATH}")
print(f"⏱ Training time: {elapsed:.2f} seconds")
print(f"🏆 Best iteration: {model.best_iteration}")
print(f"🎯 Best score: {model.best_score['valid_1']['auc']:.6f}")

# === Evaluate ===
y_pred = model.predict(X_val, num_iteration=model.best_iteration)
auc = roc_auc_score(y_val, y_pred)
acc = accuracy_score(y_val, (y_pred > 0.5).astype(int))
print(f"🏁 AUC = {auc:.4f} | ACC = {acc:.4f}")

# === Feature importance ===
imp = pd.DataFrame({
    "Feature": FORECAST_FEATURES,
    "Importance": model.feature_importance()
}).sort_values("Importance", ascending=False)
print("\n🔥 Top 15 important features:")
print(imp.head(15))
