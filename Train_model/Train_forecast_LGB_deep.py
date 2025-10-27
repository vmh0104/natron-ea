import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

def train_forecast_model(csv_path="training_dataset_SMC.csv", model_path="forecast_head_trend.txt"):
    print("📘 Loading dataset for trend forecasting...")
    df = pd.read_csv(csv_path)
    df = df.dropna()

    # Xác định feature và target
    FEATURES = [
        "EMA_20", "EMA_50", "EMA_200", "RSI",
        "MACD", "MACD_signal", "ATR14",
        "BOS_up", "BOS_down", "CHOCH_up", "CHOCH_down",
        "OB_strength_bull", "OB_strength_bear", "body_over_ATR",
        "EMA20_slope", "EMA50_slope", "trend_strength",
        "volatility_index", "momentum_bias", "trend_adj", "volatility_bin"
    ]
    
    TARGET = "future_dir"  # 1 = tăng, 0 = giảm
    if TARGET not in df.columns:
        raise ValueError("Dataset must include 'future_dir' column (1=up, 0=down).")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"🔧 Training LightGBM model on {len(X_train)} samples...")

    params = {
        "objective": "binary",
        "metric": ["auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "learning_rate": 0.005,
        "num_leaves": 128,
        "max_depth": -1,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "min_data_in_leaf": 50,
        "lambda_l1": 0.1,
        "lambda_l2": 0.2,
        "verbose": -1
    }

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)

    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_train, lgb_val],
        num_boost_round=3000,
        early_stopping_rounds=100,
        feature_pre_filter=False,
        verbose_eval=200
    )

    # Dự đoán và đánh giá
    y_pred = model.predict(X_val, num_iteration=model.best_iteration)
    auc = roc_auc_score(y_val, y_pred)
    acc = accuracy_score(y_val, (y_pred > 0.5).astype(int))

    print(f"🏁 AUC = {auc:.4f} | ACC = {acc:.4f}")

    # Tính tầm quan trọng
    imp = pd.DataFrame({
        "Feature": model.feature_name(),
        "Importance": model.feature_importance()
    }).sort_values(by="Importance", ascending=False)
    print("\n🔥 Top 15 important features:")
    print(imp.head(15))

    # Lưu model
    model.save_model(model_path)
    print(f"✅ Saved forecast model → {model_path}")

    return model, imp
