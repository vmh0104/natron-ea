# train_forecast_transformer.py
# -------------------------------------------------------
# Train Transformer dự báo hướng nến (forecast head) — regime-aware
# - Input: CSV đã merge H1 + M15 (vd: data/btcusdt_forecast_merged.csv)
# - Output:
#   models/forecast_scaler.pkl
#   models/models_g941/BULL_STRONG.pt ... (1 model / regime)
# -------------------------------------------------------

import os
import argparse
import json
from pathlib import Path
import math
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score
import joblib
import random

# ----------------------------
# Forecast feature set (21 biến)
# ----------------------------
FORECAST_FEATURES = [
    "EMA_20", "EMA_50", "EMA_200", "RSI",
    "MACD", "MACD_signal", "ATR14",
    "BOS_up", "BOS_down", "CHOCH_up", "CHOCH_down",
    "OB_strength_bull", "OB_strength_bear", "body_over_ATR",
    "EMA20_slope", "EMA50_slope", "trend_strength",
    "volatility_index", "momentum_bias", "trend_adj", "volatility_bin"
]

REGIMES = ["BULL_STRONG", "BULL_WEAK", "BEAR_STRONG", "BEAR_WEAK", "RANGE", "VOLATILE"]

# ----------------------------
# Utils
# ----------------------------
def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Build missing features (na ná server)
# ----------------------------
def build_forecast_block(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()

    # MACD_hist nếu chưa có
    if "MACD_hist" not in f.columns and ("MACD" in f.columns and "MACD_signal" in f.columns):
        f["MACD_hist"] = f["MACD"] - f["MACD_signal"]

    # Body_pct nếu có open/close
    if "Body_pct" not in f.columns and ("open" in f.columns and "close" in f.columns):
        f["Body_pct"] = (f["close"] - f["open"]) / f["open"].replace(0, np.nan)
        f["Body_pct"] = f["Body_pct"].fillna(0.0)

    # body_over_ATR
    if "body_over_ATR" not in f.columns:
        if "Body_pct" in f.columns and "ATR14" in f.columns:
            f["body_over_ATR"] = f["Body_pct"].abs() / (f["ATR14"].replace(0, np.nan))
            f["body_over_ATR"] = f["body_over_ATR"].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        else:
            f["body_over_ATR"] = 0.0

    # EMA slopes nếu chưa có (xấp xỉ diff rate)
    if "EMA20_slope" not in f.columns and "EMA_20" in f.columns:
        f["EMA20_slope"] = f["EMA_20"].pct_change().fillna(0.0)
    if "EMA50_slope" not in f.columns and "EMA_50" in f.columns:
        f["EMA50_slope"] = f["EMA_50"].pct_change().fillna(0.0)

    # trend_strength nếu chưa có (xấp xỉ EMA20 vs EMA50 normalized)
    if "trend_strength" not in f.columns and ("EMA_20" in f.columns and "EMA_50" in f.columns):
        f["trend_strength"] = (f["EMA_20"] - f["EMA_50"]) / (f["EMA_50"].replace(0, np.nan))
        f["trend_strength"] = f["trend_strength"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # volatility_index (xấp xỉ ATR_norm)
    if "volatility_index" not in f.columns:
        if "ATR14" in f.columns and "close" in f.columns:
            f["volatility_index"] = f["ATR14"] / f["close"].replace(0, np.nan)
            f["volatility_index"] = f["volatility_index"].fillna(0.0)
        else:
            f["volatility_index"] = 0.0

    # momentum_bias (xấp xỉ RSI normalized)
    if "momentum_bias" not in f.columns and "RSI" in f.columns:
        f["momentum_bias"] = (f["RSI"] - 50.0) / 50.0
    if "momentum_bias" not in f.columns:
        f["momentum_bias"] = 0.0

    # trend_adj (xấp xỉ EMA20_slope - EMA50_slope)
    if "trend_adj" not in f.columns:
        if "EMA20_slope" in f.columns and "EMA50_slope" in f.columns:
            f["trend_adj"] = f["EMA20_slope"] - f["EMA50_slope"]
        else:
            f["trend_adj"] = 0.0

    # volatility_bin (discretize volatility_index)
    if "volatility_bin" not in f.columns:
        v = f["volatility_index"] if "volatility_index" in f.columns else 0.0
        if isinstance(v, (int, float)):
            f["volatility_bin"] = 0
        else:
            f["volatility_bin"] = pd.qcut(v, q=5, labels=False, duplicates="drop").fillna(0)

    # BOS/CHOCH/OB_strength nếu thiếu → 0
    for col in ["BOS_up", "BOS_down", "CHOCH_up", "CHOCH_down",
                "OB_strength_bull", "OB_strength_bear"]:
        if col not in f.columns:
            f[col] = 0.0

    # EMA/RSI/ATR nếu thiếu → 0
    for col in ["EMA_20","EMA_50","EMA_200","RSI","MACD","MACD_signal","ATR14"]:
        if col not in f.columns:
            f[col] = 0.0

    # Bảo đảm đủ 21 feature
    for col in FORECAST_FEATURES:
        if col not in f.columns:
            f[col] = 0.0

    return f

# ----------------------------
# Regime labeling (proxy)
# ----------------------------
# ----------------------------
# Smart Regime Detection (V6)
# ----------------------------
def compute_regime_block(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()

    # --- Đảm bảo cột cần thiết ---
    if "ADX" not in f.columns:
        f["ADX"] = 20.0
    if "EMA_20" not in f.columns or "EMA_50" not in f.columns:
        f["EMA_20"] = f["close"].ewm(span=20).mean()
        f["EMA_50"] = f["close"].ewm(span=50).mean()
    if "ATR14" not in f.columns:
        f["ATR14"] = f["close"].diff().abs().rolling(14).mean()

    # --- Tính các giá trị cơ bản ---
    f["volatility_index"] = f["ATR14"] / f["close"].replace(0, np.nan)
    f["ema_ratio"] = (f["EMA_20"] - f["EMA_50"]) / f["EMA_50"].replace(0, np.nan)

    # --- Debug: xem phân phối gốc ---
    print("🔍 Debug regime computation:")
    print(f.describe()[["ATR14", "EMA_20", "EMA_50", "ADX"]])
    print("Volatility index range:", f["volatility_index"].min(), "→", f["volatility_index"].max())
    print("EMA ratio range:", f["ema_ratio"].min(), "→", f["ema_ratio"].max())

    # --- Phân loại theo quantile (tự động học ngưỡng) ---
    adx_q = f["ADX"].quantile([0.25, 0.5, 0.75]).to_list()
    vol_q = f["volatility_index"].quantile([0.25, 0.75]).to_list()
    ema_q = f["ema_ratio"].quantile([0.25, 0.75]).to_list()

    regimes = []
    for i in range(len(f)):
        adx = f["ADX"].iloc[i]
        vol = f["volatility_index"].iloc[i]
        ema = f["ema_ratio"].iloc[i]

        # --- 1️⃣ Volatility regime ---
        if vol >= vol_q[1]:
            regimes.append("VOLATILE")
            continue
        elif vol <= vol_q[0]:
            regimes.append("RANGE")
            continue

        # --- 2️⃣ Trend regime ---
        if ema >= ema_q[1]:  # xu hướng tăng rõ
            if adx >= adx_q[2]:
                regimes.append("BULL_STRONG")
            else:
                regimes.append("BULL_WEAK")
        elif ema <= ema_q[0]:  # xu hướng giảm rõ
            if adx >= adx_q[2]:
                regimes.append("BEAR_STRONG")
            else:
                regimes.append("BEAR_WEAK")
        else:
            regimes.append("RANGE")

    f["regime"] = regimes

    # Debug: thống kê phân phối
    dist = f["regime"].value_counts(normalize=True).round(3).to_dict()
    print(f"📊 Regime distribution: {dist}")

    return f

# ----------------------------
# Sequence dataset
# ----------------------------
class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def build_sequences(df: pd.DataFrame, features: List[str], seq_len: int, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo mẫu (seq_len, n_features) -> label (binary).
    Dùng sliding window theo thời gian (không shuffle ở đây).
    """
    Xs, ys = [], []
    vals = df[features].to_numpy(dtype=np.float32)
    tgt  = df[target_col].to_numpy(dtype=np.float32)
    for i in range(seq_len, len(df)):
        Xs.append(vals[i-seq_len:i])
        ys.append(tgt[i])
    return np.stack(Xs), np.array(ys)

# ----------------------------
# Transformer model
# ----------------------------
class ForecastTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.input = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model*4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, 1)  # binary logit
        )

    def forward(self, x):  # x: (B, T, F)
        x = self.input(x)               # (B, T, d_model)
        h = self.encoder(x)             # (B, T, d_model)
        h = h.mean(dim=1)               # pool
        logit = self.head(h).squeeze(-1)
        return logit

# ----------------------------
# Train one regime
# ----------------------------
def train_one_regime(df_reg: pd.DataFrame,
                     features: List[str],
                     scaler: StandardScaler,
                     seq_len: int,
                     device: torch.device,
                     epochs: int = 15,
                     batch_size: int = 256,
                     lr: float = 1e-3) -> Dict[str, float]:

    # Skip if not enough rows
    if len(df_reg) < (seq_len + 200):
        return {"skip": True, "reason": f"too_few_rows({len(df_reg)})"}

    # Scale by global scaler
    X_all = scaler.transform(df_reg[features].to_numpy(dtype=np.float32))
    df_scaled = pd.DataFrame(X_all, columns=features, index=df_reg.index)
    df_scaled["future_dir"] = df_reg["future_dir"].values

    # Train/valid split (time-based)
    n = len(df_scaled)
    n_train = int(n*0.8)
    df_train = df_scaled.iloc[:n_train].copy()
    df_valid = df_scaled.iloc[n_train:].copy()

    Xtr, ytr = build_sequences(df_train, features, seq_len, "future_dir")
    Xva, yva = build_sequences(df_valid, features, seq_len, "future_dir")

    if len(Xtr) < 100 or len(Xva) < 50:
        return {"skip": True, "reason": f"too_few_sequences(tr={len(Xtr)}, va={len(Xva)})"}

    tr_loader = DataLoader(SeqDataset(Xtr, ytr), batch_size=batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(SeqDataset(Xva, yva), batch_size=batch_size, shuffle=False)

    model = ForecastTransformer(input_dim=len(features)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_auc, best_state = 0.0, None
    for ep in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logit = model(xb)
            loss = criterion(logit, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= (len(tr_loader.dataset) if len(tr_loader.dataset)>0 else 1)

        # Valid
        model.eval()
        all_logits, all_y = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device)
                logit = model(xb)
                all_logits.append(logit.cpu().numpy())
                all_y.append(yb.numpy())
        if len(all_logits)==0:
            break
        logits = np.concatenate(all_logits)
        ytrue  = np.concatenate(all_y)
        probs  = 1/(1+np.exp(-logits))
        auc = roc_auc_score(ytrue, probs)
        acc = accuracy_score(ytrue, (probs>0.5).astype(int))

        print(f"   ep={ep:02d} | loss={tr_loss:.4f} | val_auc={auc:.4f} | val_acc={acc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    info = {"skip": False, "best_auc": float(best_auc)}
    return {"model": model, "state": best_state, "info": info}

# ----------------------------
# MAIN
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True,
                        help="CSV merged (e.g., /Users/macmini/Natron/Train_model/btcusdt_forecast_merged.csv)")
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    args = parser.parse_args()

    set_all_seeds(42)

    # Device pick
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"🖥️ Device = {device}")

    # Load CSV
    df = pd.read_csv(args.data)

    # Chuẩn hoá tên cột cơ bản
    cols_lower = {c: c.strip() for c in df.columns}
    df.rename(columns=cols_lower, inplace=True)

    # Nếu có cột time (không bắt buộc)
    time_col = None
    for c in df.columns:
        lc = c.lower()
        if lc in ["time", "timestamp", "datetime", "date"]:
            time_col = c
            break
    if time_col:
        try:
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            df = df.sort_values(time_col).reset_index(drop=True)
        except:
            pass

    # Bảo đảm có 'future_dir' (0/1)
    if "future_dir" not in df.columns:
        raise ValueError("CSV must contain 'future_dir' (0/1) label column.")

    # Build/Fill features cho forecast
    df = build_forecast_block(df)

    # Tạo regime proxy (nếu chưa có)
    if "regime" not in df.columns:
        df = compute_regime_block(df)

    # Drop NaN
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Fit scaler GLOBAL trên toàn bộ dataset, chỉ các FORECAST_FEATURES
    X_all = df[FORECAST_FEATURES].to_numpy(dtype=np.float32)
    scaler = StandardScaler()
    scaler.fit(X_all)

    # Save scaler (đúng đường dẫn server dùng)
    ensure_dir(Path("models_btc"))
    joblib.dump(scaler, "models_btc/forecast_scaler.pkl")
    print("💾 Saved scaler → models_btc/forecast_scaler.pkl")

    # Train riêng từng regime
    out_dir = Path("models_btc/models_g941")
    ensure_dir(out_dir)

    results = {}
    for regime in REGIMES:
        dfr = df[df["regime"] == regime].reset_index(drop=True)
        print(f"\n==============================")
        print(f"🚦 Train regime: {regime} | rows={len(dfr)}")
        tr = train_one_regime(dfr, FORECAST_FEATURES, scaler, args.seq_len, device,
                              epochs=args.epochs, batch_size=args.batch_size)
        if tr.get("skip", False):
            print(f"⚠️ Skip regime {regime}: {tr.get('reason')}")
            results[regime] = {"status": "skipped", "reason": tr.get("reason")}
            continue

        model: ForecastTransformer = tr["model"]
        best_state = tr["state"]
        if best_state is not None:
            model.load_state_dict(best_state, strict=True)

        # Lưu model .pt (server sẽ torch.load thẳng và gọi model(x))
        save_path = out_dir / f"{regime}.pt"
        torch.save(model, save_path)
        print(f"✅ Saved model → {save_path}")
        results[regime] = {"status": "ok", "val_auc": tr["info"]["best_auc"]}

    # Summary
    print("\n📊 Summary:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()