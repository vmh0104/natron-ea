# ======================================================
# 🚀 Natron V5 Realtime Server (Final Logging Edition)
# ======================================================
# - Neuron V4.6 (6 regimes)
# - LightGBM Fusion (BUY/SELL)
# - EntryStable YAML config
# - Robust JSON parsing for MQL5 (strips \x00 and whitespace)
# - Console log realtime: regime, ctx, LGB probs, signal
# ======================================================

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
import os, json, warnings
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import yaml
import traceback




warnings.filterwarnings("ignore", message="enable_nested_tensor")
warnings.filterwarnings("ignore", message="X does not have valid feature names")
app = FastAPI(title="Natron V5 Server")

# ======================================================
# 1️⃣ Paths & Config
# ======================================================
MODEL_DIR   = "models"
CONFIG_FILE = "configs/Natron_EntryStable_Config.yaml"

MODEL_PATH   = f"{MODEL_DIR}/natron_multi_regime.pt"
ENCODER_PATH = f"{MODEL_DIR}/regime_label_encoder.pkl"
SCALER_PATH  = f"{MODEL_DIR}/regime_scaler.pkl"
LGB_BUY_PATH  = f"{MODEL_DIR}/model_buy_LGB_ATR.pkl"
LGB_SELL_PATH = f"{MODEL_DIR}/model_sell_LGB_ATR.pkl"

# --- Device selection (with override) ---
def select_device():
    override = os.getenv("NATRON_DEVICE", "").strip().lower()
    # delay CONFIG reading until after load_config; fall back to env here
    def _pick(auto_pref: str = "mps>cuda>cpu"):
        prefs = [p.strip() for p in auto_pref.split(">")]
        for p in prefs:
            if p == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps"), "mps"
            if p == "cuda" and torch.cuda.is_available():
                return torch.device("cuda"), "cuda"
            if p == "cpu":
                return torch.device("cpu"), "cpu"
        return torch.device("cpu"), "cpu"

    if override:
        wanted = override
        if wanted == "mps" and (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            dev = torch.device("mps"); name = "mps"
        elif wanted == "cuda" and torch.cuda.is_available():
            dev = torch.device("cuda"); name = "cuda"
        else:
            dev, name = _pick()
            print(f"⚠️ Requested device '{override}' not available → falling back to {name}")
    else:
        dev, name = _pick()

    # diagnostics
    mps_avail  = getattr(torch.backends, "mps", None)
    mps_avail  = (mps_avail.is_available() if mps_avail else False)
    mps_built  = getattr(torch.backends, "mps", None)
    mps_built  = (mps_built.is_built() if mps_built else False)
    print(f"🚀 Torch device selected: {dev}")
    print(f"🔥 CUDA available={torch.cuda.is_available()} | MPS available={mps_avail} (built={mps_built}) | torch={torch.__version__}")
    return dev

# DEVICE will be finalized after CONFIG is loaded (allow YAML override)
DEVICE = None

# ======================================================
# 2️⃣ Features
# ======================================================
FEATURES_LGB = [
    "RSI","EMA_20","EMA_50","EMA_200",
    "MACD","MACD_signal","MACD_hist",
    "ATR14","hour","dow",
    "dist_to_POC","dist_to_VAH","dist_to_VAL",
    "inside_VA","ATR_norm",
    "EMA20_slope","EMA50_slope","Body_pct",
    "in_premium","in_discount","dist_to_mid",
    "near_EQH","near_EQL","sweep_up","sweep_down",
    "OB_strength_bull","OB_strength_bear"
]

FEATURES_NEURON = [
    "ADX","ATR_norm","trend_strength","trend_slope_delta",
    "Body_pct","EMA20_slope","EMA50_slope","vol_regime"
]

# ======================================================
# 3️⃣ Load YAML Config (+ safe defaults)
# ======================================================
def load_config(path: str) -> dict:
    cfg = {}
    try:
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"⚠️ Could not load YAML config '{path}': {e}")
        cfg = {}
    # Safe defaults
    cfg.setdefault("entry_factor", 1.4)
    cfg.setdefault("sl_atr_mult", 2.0)
    cfg.setdefault("tp_atr_mult", 4.0)
    cfg.setdefault("min_context", 0.55)
    cfg.setdefault("allow_in_regimes", ["BULL_STRONG","BEAR_STRONG","BULL_WEAK","BEAR_WEAK"])
    cfg.setdefault("enable_ctx_boost", True)
    cfg.setdefault("ctx_boost_value", 0.10)
    cfg.setdefault("strong_regimes", ["BULL_STRONG","BEAR_STRONG"])
    # Default auto volatility adjust config if missing
    cfg.setdefault("auto_volatility_adjust", {
        "enabled": True,
        "atr_thresholds": {"high": 30},
        "volatile_params": {
            "entry_factor": 1.5,
            "sl_atr_mult": 3.0,
            "tp_atr_mult": 6.0,
            "trail_trigger": 1.4,
            "trail_step": 0.15
        }
    })
    return cfg

CONFIG = load_config(CONFIG_FILE)

# ======================================================
# 🔄 Auto-reload YAML Config
# ======================================================
def get_config() -> dict:
    """Read config file every call to enable auto-reload."""
    return load_config(CONFIG_FILE)

# Finalize device selection with possible YAML override
if DEVICE is None:
    yaml_dev = str(CONFIG.get("device", "")).strip().lower()
    if yaml_dev:
        os.environ["NATRON_DEVICE"] = yaml_dev
    DEVICE = select_device()

# ======================================================
# 4️⃣ Neuron (Transformer V4.6)
# ======================================================
class RegimeTransformer(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=128, num_heads=4, num_layers=2, num_classes=6, dropout=0.30):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=False
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        # x: (batch, input_dim)
        x = self.input_proj(x).unsqueeze(0)  # (1, batch, hidden)
        x = self.encoder(x).mean(0)          # (batch, hidden)
        return self.head(x)                  # (batch, classes)

def load_neuron():
    try:
        print(f"⚙️ Device: {DEVICE}")
        le = joblib.load(ENCODER_PATH)
        scaler = joblib.load(SCALER_PATH)
        model = RegimeTransformer(input_dim=len(FEATURES_NEURON), num_classes=len(le.classes_)).to(DEVICE)
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state, strict=True)
        model.eval()
        print("✅ Loaded Neuron model + encoder + scaler")
        return model, le, scaler
    except Exception as e:
        print("❌ Neuron load error:", e)
        raise

neuron, le, neuron_scaler = load_neuron()

# ======================================================
# 5️⃣ Load LightGBM
# ======================================================
def load_lgb_any(path: str):
    if not os.path.exists(path):
        print(f"⚠️ LGB file not found: {path}")
        return None, None
    obj = joblib.load(path)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("threshold", None)
    return obj, None

lgb_buy, thr_buy   = load_lgb_any(LGB_BUY_PATH)
lgb_sell, thr_sell = load_lgb_any(LGB_SELL_PATH)
print(f"📦 LGB loaded → BUY:{bool(lgb_buy)} | SELL:{bool(lgb_sell)}")

# ======================================================
# 5.1️⃣ Forecast Model Loader
# ======================================================
import glob
from pathlib import Path
import pickle

FORECAST_MODEL_DIR = "models/models_g941"
FORECAST_LGB_HEAD = "models/forecast_head_best.txt"
FORECAST_SCALER = "models/forecast_scaler.pkl"

# Load all transformer models in models/models_g941
forecast_transformers = {}
# ✅ Cho phép load cả .pt, .keras, .h5 để tránh thiếu model
if Path(FORECAST_MODEL_DIR).exists():
    for ext in ["*.pt", "*.keras", "*.h5"]:
        for pth in glob.glob(f"{FORECAST_MODEL_DIR}/{ext}"):
            regime = Path(pth).stem
            try:
                if pth.endswith(".pt"):
                    model = torch.load(pth, map_location=DEVICE)
                else:
                    import tensorflow as tf
                    model = tf.keras.models.load_model(pth)
                model.eval() if hasattr(model, "eval") else None
                forecast_transformers[regime] = model
                print(f"✅ Loaded forecast model for regime: {regime}")
            except Exception as e:
                print(f"❌ Error loading forecast model {pth}: {e}")
else:
    print(f"⚠️ Forecast transformer dir not found: {FORECAST_MODEL_DIR}")

import lightgbm as lgb

forecast_lgb_head = None
if Path(FORECAST_LGB_HEAD).exists():
    try:
        if FORECAST_LGB_HEAD.endswith(".txt"):
            forecast_lgb_head = lgb.Booster(model_file=FORECAST_LGB_HEAD)
            print("✅ Loaded forecast LGB head (LightGBM Booster)")
        else:
            forecast_lgb_head = joblib.load(FORECAST_LGB_HEAD)
            print("✅ Loaded forecast LGB head (joblib format)")
    except Exception as e:
        print(f"❌ Error loading forecast LGB head: {e}")
else:
    print(f"⚠️ Forecast LGB head file not found: {FORECAST_LGB_HEAD}")

# Load forecast scaler
forecast_scaler = None
if Path(FORECAST_SCALER).exists():
    try:
        import joblib
        forecast_scaler = joblib.load(FORECAST_SCALER, mmap_mode=None)
        print("✅ Loaded forecast scaler (joblib)")
    except Exception as e:
        print(f"❌ Error loading forecast scaler via joblib: {e}")
        try:
            import pickle
            with open(FORECAST_SCALER, "rb") as f:
                forecast_scaler = pickle.load(f, fix_imports=True, encoding="bytes")
            print("✅ Loaded forecast scaler (pickle fallback)")
        except Exception as e2:
            print(f"❌ Forecast scaler final load failed: {e2}")
            forecast_scaler = None
else:
    print(f"⚠️ Forecast scaler file not found: {FORECAST_SCALER}")

# Forecast model feature keys (đúng 21 trường mà mô hình Forecast được train)
FORECAST_FEATURES = [
    "EMA_20", "EMA_50", "EMA_200", "RSI",
    "MACD", "MACD_signal", "ATR14",
    "BOS_up", "BOS_down", "CHOCH_up", "CHOCH_down",
    "OB_strength_bull", "OB_strength_bear", "body_over_ATR",
    "EMA20_slope", "EMA50_slope", "trend_strength",
    "volatility_index", "momentum_bias", "trend_adj", "volatility_bin"
]

# ======================================================
# 🧮 Forecast Feature Builder (auto-compute missing features)
# ======================================================
def build_forecast_features(feats: dict) -> dict:
    """
    Tự động tính toán các feature còn thiếu cho Forecast từ JSON đầu vào.
    Dựa trên các trường hiện có trong EA (ATR14, EMA20, EMA50, Body_pct, RSI...).
    """
    import math
    f = dict(feats)  # shallow copy

    # ATR_norm: ATR14 / close
    if "ATR_norm" not in f or not f.get("ATR_norm"):
        atr = f.get("ATR14") or f.get("atr") or f.get("atr14")
        close = f.get("close") or f.get("Close") or f.get("EMA_20") or f.get("EMA_50")
        try:
            if atr is not None and close is not None and float(close) != 0:
                f["ATR_norm"] = float(atr) / float(close)
        except Exception:
            pass

    # EMA slopes: first difference or percent change, if not provided
    for ema, slope_key in [("EMA_20", "EMA20_slope"), ("EMA_50", "EMA50_slope")]:
        if slope_key not in f or not f.get(slope_key):
            ema_now = f.get(ema)
            ema_prev = f.get(f"{ema}_prev") or f.get(f"{ema}_1")
            try:
                if ema_now is not None and ema_prev is not None and float(ema_prev) != 0:
                    f[slope_key] = (float(ema_now) - float(ema_prev)) / float(ema_prev)
            except Exception:
                pass

    # Body_pct: (close-open)/open
    if "Body_pct" not in f or not f.get("Body_pct"):
        close = f.get("close") or f.get("Close")
        open_ = f.get("open") or f.get("Open")
        try:
            if open_ is not None and float(open_) != 0 and close is not None:
                f["Body_pct"] = (float(close) - float(open_)) / float(open_)
        except Exception:
            pass

    # MACD_hist: MACD - MACD_signal
    if "MACD_hist" not in f or not f.get("MACD_hist"):
        macd = f.get("MACD")
        macd_sig = f.get("MACD_signal")
        try:
            if macd is not None and macd_sig is not None:
                f["MACD_hist"] = float(macd) - float(macd_sig)
        except Exception:
            pass

    # hour, dow: try infer from timestamp if not present
    import datetime
    if ("hour" not in f or not f.get("hour")) or ("dow" not in f or not f.get("dow")):
        ts = f.get("timestamp") or f.get("time") or f.get("datetime")
        dt = None
        if ts:
            try:
                if isinstance(ts, (int, float)):
                    dt = datetime.datetime.utcfromtimestamp(float(ts))
                elif isinstance(ts, str):
                    # Try ISO8601
                    dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except Exception:
                dt = None
        if dt:
            if "hour" not in f or not f.get("hour"):
                f["hour"] = dt.hour
            if "dow" not in f or not f.get("dow"):
                f["dow"] = dt.weekday()

    # dist_to_POC, dist_to_VAH, dist_to_VAL: price - level
    close = f.get("close") or f.get("Close")
    for key, lvl in [("dist_to_POC", "POC"), ("dist_to_VAH", "VAH"), ("dist_to_VAL", "VAL")]:
        if key not in f or not f.get(key):
            level = f.get(lvl) or f.get(lvl.lower())
            try:
                if close is not None and level is not None:
                    f[key] = float(close) - float(level)
            except Exception:
                pass

    # inside_VA: 1 if close between VAL and VAH
    if "inside_VA" not in f or not f.get("inside_VA"):
        vah = f.get("VAH") or f.get("vah")
        val = f.get("VAL") or f.get("val")
        try:
            if close is not None and vah is not None and val is not None:
                f["inside_VA"] = 1.0 if float(val) <= float(close) <= float(vah) else 0.0
        except Exception:
            pass

    # in_premium, in_discount: close > VAH or close < VAL
    if "in_premium" not in f or not f.get("in_premium"):
        vah = f.get("VAH") or f.get("vah")
        try:
            if close is not None and vah is not None:
                f["in_premium"] = 1.0 if float(close) > float(vah) else 0.0
        except Exception:
            pass
    if "in_discount" not in f or not f.get("in_discount"):
        val = f.get("VAL") or f.get("val")
        try:
            if close is not None and val is not None:
                f["in_discount"] = 1.0 if float(close) < float(val) else 0.0
        except Exception:
            pass

    # dist_to_mid: close - (VAH+VAL)/2
    if "dist_to_mid" not in f or not f.get("dist_to_mid"):
        vah = f.get("VAH") or f.get("vah")
        val = f.get("VAL") or f.get("val")
        try:
            if close is not None and vah is not None and val is not None:
                mid = (float(vah) + float(val)) / 2
                f["dist_to_mid"] = float(close) - mid
        except Exception:
            pass

    # near_EQH, near_EQL: abs(close - EQH/EQL) < ATR14*0.2
    atr = f.get("ATR14") or f.get("atr") or f.get("atr14")
    for key, lvl in [("near_EQH", "EQH"), ("near_EQL", "EQL")]:
        if key not in f or not f.get(key):
            level = f.get(lvl) or f.get(lvl.lower())
            try:
                if close is not None and level is not None and atr is not None:
                    f[key] = 1.0 if abs(float(close) - float(level)) < float(atr) * 0.2 else 0.0
            except Exception:
                pass

    # sweep_up, sweep_down: bool flags (default 0)
    if "sweep_up" not in f:
        f["sweep_up"] = 0.0
    if "sweep_down" not in f:
        f["sweep_down"] = 0.0

    # OB_strength_bull, OB_strength_bear: default 0 if missing
    for key in ["OB_strength_bull", "OB_strength_bear"]:
        if key not in f:
            f[key] = 0.0

    # Fill missing EMA/RSI/MACD with 0 if not present (safe fallback)
    for k in ["RSI","EMA_20","EMA_50","EMA_200","MACD","MACD_signal"]:
        if k not in f:
            f[k] = 0.0

    # Fill all forecast features with 0 if missing (final pass)
    for k in FORECAST_FEATURES:
        if k not in f:
            f[k] = 0.0

    return f

# ======================================================
# 6.1️⃣ Forecast Inference
# ======================================================
def forecast_infer(features: dict, regime: str = None):
    import numpy as np
    try:
        X = extract_block(features, FORECAST_FEATURES)

        # --- Scaler: check feature count, fallback if mismatch ---
        if forecast_scaler is not None:
            try:
                # Check expected n_features
                expected = getattr(forecast_scaler, "n_features_in_", None)
                if expected is not None and X.shape[1] != expected:
                    X_scaled = X.to_numpy(dtype=np.float32)
                else:
                    X_scaled = forecast_scaler.transform(X.to_numpy(dtype=np.float32))
            except Exception as e:
                X_scaled = X.to_numpy(dtype=np.float32)
        else:
            X_scaled = X.to_numpy(dtype=np.float32)

        model = forecast_transformers.get(regime) or next(iter(forecast_transformers.values()), None)

        p_tf = None
        if model is not None:
            # Keras model check: has 'predict' method
            if hasattr(model, "predict"):
                import numpy as np
                # X_scaled: (1, 21) or (21,)
                # Reshape to (1, 32, 21) by repeating feature vector 32 times
                # X_scaled is (1, 21) (from DataFrame), so squeeze to (21,)
                feat_vec = X_scaled[0] if X_scaled.shape[0] == 1 else X_scaled
                X_keras = np.tile(feat_vec, (32, 1)).reshape(1, 32, -1)  # (1, 32, 21)
                p_tf = float(model.predict(X_keras, verbose=0)[0][0])
            else:
                xt = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    logits = model(xt)
                    p_tf = float(torch.sigmoid(logits).cpu().numpy()[0][0])

        p_lgb = None
        if forecast_lgb_head is not None:
            try:
                if hasattr(forecast_lgb_head, "predict_proba"):
                    p_lgb = float(forecast_lgb_head.predict_proba(X)[:,1][0])
                else:
                    y_pred = forecast_lgb_head.predict(X)
                    p_lgb = float(y_pred[0] if isinstance(y_pred, (list, np.ndarray)) else y_pred)
            except Exception as e:
                print(f"   ⚠️ forecast_lgb_head error: {e}")

        forecast_vote = ((p_tf or 0.5) + (p_lgb or 0.5)) / 2 - 0.5
        return {"p_tf": p_tf or 0.5, "p_lgb": p_lgb or 0.5, "forecast_vote": forecast_vote}

    except Exception as e:
        import traceback
        print("❌ forecast_infer() failed:", e)
        traceback.print_exc()
        return {"p_tf": 0.5, "p_lgb": 0.5, "forecast_vote": 0.0}

# ======================================================
# 6️⃣ Inference helpers
# ======================================================
def extract_block(feat: Dict[str, Any], keys: List[str]) -> pd.DataFrame:
    return pd.DataFrame([[feat.get(k, 0) for k in keys]], columns=keys)

def neuron_infer(feat: Dict[str, Any]) -> Dict[str, Any]:
    # Warmup to reduce first-call latency on MPS/CUDA
    if str(DEVICE) in ("mps", "cuda"):
        try:
            torch.manual_seed(0)
        except Exception:
            pass
    config = get_config()
    X = extract_block(feat, FEATURES_NEURON)
    x_np = neuron_scaler.transform(X.to_numpy(dtype=np.float32))
    xt = torch.tensor(x_np, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        logits = neuron(xt)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    classes = list(le.classes_)
    proba_map = {f"proba_{cls}": float(p) for cls, p in zip(classes, probs)}

    # aggregate by direction
    bull_p = proba_map.get("proba_BULL_STRONG", 0.0) + proba_map.get("proba_BULL_WEAK", 0.0)
    bear_p = proba_map.get("proba_BEAR_STRONG", 0.0) + proba_map.get("proba_BEAR_WEAK", 0.0)
    side_p = proba_map.get("proba_RANGE", 0.0) + proba_map.get("proba_VOLATILE", 0.0)

    ctx_strength = float(abs(bull_p - bear_p))
    direction = "BULL" if bull_p > bear_p else "BEAR"
    pred_label = classes[int(np.argmax(probs))]
    context = direction if ctx_strength >= config["min_context"] else "SIDE"
    context_confidence = float(max(bull_p, bear_p, side_p))

    return {
        "regime": pred_label,
        "direction": direction,
        "context": context,
        "context_strength": float(ctx_strength),
        "context_confidence": context_confidence,
        "context_probs": {"bull": float(bull_p), "bear": float(bear_p), "side": float(side_p)},
        "probs": proba_map
    }

# ======================================================
# 🧠 Smart Regime Switch: EMA/RSI based regime logic
# ======================================================
def smart_regime_switch(neu: dict, feats: dict) -> dict:
    """
    Smart Regime Switch (Pro Edition):
    - Dựa trên EMA/RSI/OB_strength/ATR/context để phát hiện đảo chiều sớm và tăng cường logic chuyển pha.
    - Giúp mô hình phản ứng nhanh khi thị trường đổi hướng, nhưng tránh nhiễu khi ATR hoặc context yếu.
    """
    try:
        old_regime = neu.get("regime", "")
        rsi = float(feats.get("RSI", 50))
        ema20 = float(feats.get("EMA_20", 0))
        ema50 = float(feats.get("EMA_50", 0))
        ob_bear = float(feats.get("OB_strength_bear", 0.0))
        atr = float(feats.get("ATR14", 0.0))
        ctx_strength = float(neu.get("context_strength", 0.0))

        # --- Guard conditions ---
        if ctx_strength < 0.4:
            # context yếu → bỏ qua điều chỉnh
            return neu
        if atr > 300:
            # ATR spike → tạm thời không đổi chế độ
            return neu

        # --- Signal flags ---
        ema_cross_up = ema20 > ema50
        ema_cross_down = ema20 < ema50
        high_rsi = rsi > 55
        low_rsi = rsi < 45
        weak_ob_bear = ob_bear < 0.2

        # --- Regime switching logic ---
        regime = old_regime
        reasons = []

        if "BEAR_STRONG" in old_regime and (ema_cross_up or high_rsi or weak_ob_bear):
            regime = "BEAR_WEAK"
            if ema_cross_up: reasons.append("EMA_cross_up")
            if high_rsi: reasons.append("RSI>55")
            if weak_ob_bear: reasons.append("weak_OB_bear")
        elif "BULL_STRONG" in old_regime and (ema_cross_down or low_rsi):
            regime = "BULL_WEAK"
            if ema_cross_down: reasons.append("EMA_cross_down")
            if low_rsi: reasons.append("RSI<45")
        elif "BEAR_WEAK" in old_regime and ema_cross_down and low_rsi:
            regime = "BEAR_STRONG"
            reasons.append("trend_strengthening")
        elif "BULL_WEAK" in old_regime and ema_cross_up and high_rsi:
            regime = "BULL_STRONG"
            reasons.append("trend_strengthening")

        # --- Detailed reason log ---
        if regime != old_regime:
            reason_text = "+".join(reasons) if reasons else "early_reversal_detected"
            print(f"[SmartRegimeSwitch] {old_regime} → {regime} | ctx={ctx_strength:.3f} | ATR={atr:.1f} | RSI={rsi:.1f} | EMA20={ema20:.1f} | EMA50={ema50:.1f} | reason={reason_text}")

        neu["regime"] = regime
        return neu

    except Exception as e:
        print(f"⚠️ SmartRegimeSwitch error: {e}")
        return neu

def lgb_infer(feat: Dict[str, Any]) -> Dict[str, float]:
    if (lgb_buy is None) or (lgb_sell is None):
        return {"buy": None, "sell": None}
    X = extract_block(feat, FEATURES_LGB)
    pb = float(lgb_buy.predict_proba(X)[0][1])
    ps = float(lgb_sell.predict_proba(X)[0][1])
    return {"buy": pb, "sell": ps}

# ======================================================
# 7️⃣ Fusion Logic: Natron + LGB
# ======================================================
def fusion_decision(neu: Dict[str, Any], lgb: Dict[str, float], forecast: dict = None) -> Dict[str, Any]:
    config = get_config()
    pb, ps = lgb.get("buy"), lgb.get("sell")
    regime = neu["regime"]
    direction = neu["direction"]
    ctx = neu["context_strength"]

    # --- Auto Context Boost logic ---
    ctx_raw = float(ctx)
    boost_applied = False
    if config.get("enable_ctx_boost", False) and regime in config.get("strong_regimes", []):
        ctx_gate = min(1.0, ctx_raw + float(config.get("ctx_boost_value", 0.10)))
        boost_applied = True
    else:
        ctx_gate = ctx_raw

    if pb is None or ps is None:
        return {"signal": "NONE", "reason": "no_lgb", "buy_p": 0.0, "sell_p": 0.0, "diff": 0.0,
                "vote_score": None, "forecast_vote": None, "neuron_vote": None, "lgb_vote": None}

    THRESH_BUY, THRESH_SELL, DIFF_FILTER = 0.63, 0.63, 0.33
    MIN_CTX = config.get("min_context", 0.55)

    diff = float(abs(pb - ps))
    if ctx_gate < config.get("min_context", 0.55):
        return {
            "signal": "NONE", "reason": "weak_context", "buy_p": pb, "sell_p": ps, "diff": abs(pb - ps),
            "ctx_boost": boost_applied, "vote_score": None, "forecast_vote": None, "neuron_vote": None, "lgb_vote": None
        }

    # --- Voting logic ---
    # Neuron vote: +1 for BULL, -1 for BEAR, 0 for SIDE
    neuron_vote = 1.0 if direction == "BULL" else -1.0 if direction == "BEAR" else 0.0
    # LGB vote: +1 for buy > sell, -1 for sell > buy, 0 for tie
    lgb_vote = 1.0 if pb > ps else -1.0 if ps > pb else 0.0
    forecast_vote = None
    if forecast is not None and forecast.get("forecast_vote") is not None:
        forecast_vote = forecast["forecast_vote"]
        vote_score = 0.4 * neuron_vote + 0.4 * lgb_vote + 0.2 * forecast_vote
        # Decision by vote_score
        if vote_score > 0.1:
            signal, reason = "BUY", "vote_fusion"
        elif vote_score < -0.1:
            signal, reason = "SELL", "vote_fusion"
        else:
            signal, reason = "NONE", "vote_fusion"

        return {
            "signal": signal, "reason": reason, "buy_p": float(pb), "sell_p": float(ps), "diff": diff,
            "vote_score": vote_score, "forecast_vote": forecast_vote,
            "neuron_vote": neuron_vote, "lgb_vote": lgb_vote
        }
    else:
        # fallback to old logic if no forecast
        signal, reason = "NONE", "filter"
        # 🟩 BULLISH
        if direction == "BULL":
            if "STRONG" in regime:
                if pb >= THRESH_BUY and pb > ps and diff >= DIFF_FILTER:
                    signal, reason = "BUY", "bull_strong_buy"
                else:
                    reason = "bull_strong_block"
            else:
                if pb >= THRESH_BUY and pb > ps and diff >= DIFF_FILTER:
                    signal, reason = "BUY", "bull_weak_buy"
                elif ps >= THRESH_SELL and ps > pb and diff >= DIFF_FILTER:
                    signal, reason = "SELL", "bull_weak_sell"
        # 🟥 BEARISH
        elif direction == "BEAR":
            if "STRONG" in regime:
                if ps >= THRESH_SELL and ps > pb and diff >= DIFF_FILTER:
                    signal, reason = "SELL", "bear_strong_sell"
                else:
                    reason = "bear_strong_block"
            else:
                if ps >= THRESH_SELL and ps > pb and diff >= DIFF_FILTER:
                    signal, reason = "SELL", "bear_weak_sell"
                elif pb >= THRESH_BUY and pb > ps and diff >= DIFF_FILTER:
                    signal, reason = "BUY", "bear_weak_buy"
        return {
            "signal": signal, "reason": reason, "buy_p": float(pb), "sell_p": float(ps), "diff": diff,
            "vote_score": None, "forecast_vote": None, "neuron_vote": neuron_vote, "lgb_vote": lgb_vote
        }

# ======================================================
# 8️⃣ Entry Engine (ATR-based)
# ======================================================
def entry_engine(close: float, atr_norm: float, direction: str, ctx: float, regime: str):
    config = get_config()
    try:
        close = float(close)
        atr_norm = float(atr_norm)
    except Exception:
        # if coercion fails, raise so caller returns 422
        raise

    # gating by context + regime allowlist
    if ctx < config["min_context"]:
        return {"entry_zone": None, "sl": None, "tp": None, "risk": 0.0, "note": "weak"}
    if regime not in config["allow_in_regimes"]:
        return {"entry_zone": None, "sl": None, "tp": None, "risk": 0.0, "note": "blocked"}

    atr_abs = float(atr_norm) * float(close)

    # --- Auto Volatility Adjustment (đọc YAML động) ---
    auto_adj = config.get("auto_volatility_adjust", {})
    if auto_adj.get("enabled", False):
        atr_thresh = auto_adj.get("atr_thresholds", {}).get("high", 30)
        if atr_abs > atr_thresh:
            params = auto_adj.get("volatile_params", {})
            ef = float(params.get("entry_factor", config["entry_factor"]))
            sl_mult = float(params.get("sl_atr_mult", config["sl_atr_mult"]))
            tp_mult = float(params.get("tp_atr_mult", config["tp_atr_mult"]))
        else:
            ef = float(config["entry_factor"])
            sl_mult = float(config["sl_atr_mult"])
            tp_mult = float(config["tp_atr_mult"])
    else:
        ef = float(config["entry_factor"])
        sl_mult = float(config["sl_atr_mult"])
        tp_mult = float(config["tp_atr_mult"])

    if direction == "BULL":
        entry = close - ef * atr_abs
        sl = entry - sl_mult * atr_abs
        tp = entry + tp_mult * atr_abs
    else:
        entry = close + ef * atr_abs
        sl = entry + sl_mult * atr_abs
        tp = entry - tp_mult * atr_abs

    risk = 1.5 if ctx > 0.9 else 1.0 if ctx > 0.75 else 0.5
    return {
        "entry_zone": float(round(entry, 6)),
        "sl": float(round(sl, 6)),
        "tp": float(round(tp, 6)),
        "risk": float(risk),
        "note": "ok"
    }

# ======================================================
# 9️⃣ Logging Helper
# ======================================================
def _fmt(x):
    try:
        return f"{float(x):.3f}"
    except Exception:
        return "n/a"

def log_signal(symbol: str, neu: dict, lgb: dict, fusion: dict):
    sig = fusion.get("signal", "NONE")
    reason = fusion.get("reason", "")
    regime = neu.get("regime", "?")
    ctx = neu.get("context_strength", 0.0)
    pb = (lgb or {}).get("buy", 0.0)
    ps = (lgb or {}).get("sell", 0.0)
    arrow = "🟢BUY" if sig == "BUY" else "🔴SELL" if sig == "SELL" else "⚪NONE"
    boost_info = f"boost={'on' if neu.get('regime') in CONFIG.get('strong_regimes', []) else 'off'}"
    print(f"\n[{symbol}] {arrow} | Regime={regime:<12} Dir={neu.get('direction','?'):<5} "
          f"Ctx={_fmt(ctx)} | {boost_info} | LGB Buy={_fmt(pb)} Sell={_fmt(ps)} | Reason={reason}")

# ======================================================
# 🔟 JSON Safe Cast (avoid numpy/torch types in response)
# ======================================================
def safe_cast(value):
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (torch.Tensor,)):
        return float(value.detach().cpu().numpy())
    if isinstance(value, dict):
        return {k: safe_cast(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_cast(v) for v in value]
    return value

# ======================================================
# 🔟 API Endpoints
# ======================================================
@app.get("/")
def home():
    return {"status": "✅ Natron V5 running", "device": str(DEVICE)}

# Utility endpoint for device info
@app.get("/device")
def device_info():
    mps_avail = getattr(torch.backends, "mps", None)
    mps_info = {
        "available": (mps_avail.is_available() if mps_avail else False),
        "built": (mps_avail.is_built() if mps_avail else False)
    }
    return {
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "mps": mps_info,
        "torch_version": torch.__version__
    }

import csv
import time

# ======================================================
#  📈 CSV Logging Module
# ======================================================
LOG_FILE = "logs/natron_predictions.csv"

def append_log(data: dict):
    import os
    from pathlib import Path
    # Ensure directory exists
    log_path = Path(LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Write header if file does not exist
    write_header = not log_path.exists()
    # Define all fields in order
    fields = [
        "timestamp", "symbol",
        "buy_proba", "sell_proba", "diff",
        "regime", "direction",
        "context_strength", "context_confidence",
        "bull_p", "bear_p", "side_p",
        "signal", "reason", "boost_on",
        "entry_zone", "sl", "tp", "risk",
        "adx", "atr_norm", "close",
        "inference_time"
    ]
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({k: data.get(k, "") for k in fields})


@app.post("/predict")
async def predict(request: Request):
    # -------- Robust JSON parse (handles MQL5 \x00 tail) --------
    try:
        raw = await request.body()
        print(f"📦 RAW BYTES ({len(raw)} bytes):", raw[:200], "..." if len(raw) > 200 else "")  # 👈 log raw data

        # --- Làm sạch ký tự NULL và khoảng trắng ---
        raw = raw.replace(b"\x00", b"").strip()

        try:
            text = raw.decode("utf-8", errors="replace")
            if not text.endswith("}"):
                print(f"⚠️ WARNING: JSON không kết thúc bằng '}}' → Last 10 chars = {text[-10:]}")
            
            payload = json.loads(text)
        except Exception as e:
            print(f"❌ JSON decode error: {e}")
            return JSONResponse(status_code=422, content={"error": f"Invalid JSON: {e}"})

        print("📩 Received JSON:", payload)
    except Exception as e:
        return JSONResponse(status_code=422, content={"error": f"Invalid JSON: {e}"})

    # Support flat JSON or {"features": {...}}
    feats = payload.get("features", payload)

    # Required fields
    # close: prefer explicit, else EMA_20/EMA_50 as proxy
    close = feats.get("close", None)
    if close is None:
        close = feats.get("Close", None)
    if close is None:
        close = feats.get("EMA_20", None)
    if close is None:
        close = feats.get("EMA_50", None)

    atr_norm = feats.get("ATR_norm", 0.0)
    symbol = payload.get("symbol", "XAUUSD")

    if close is None:
        return JSONResponse(status_code=422, content={"error": "Missing key: close or EMA_20/EMA_50"})

    try:
        close = float(close)
        atr_norm = float(atr_norm)
    except Exception as e:
        return JSONResponse(status_code=422, content={"error": f"Invalid numeric format: {e}"})

    # -------- Model inference --------
    try:
        t0 = time.perf_counter()
        neu = neuron_infer(feats)
        neu = smart_regime_switch(neu, feats)
        lgb = lgb_infer(feats)

        # === Build Forecast Features (21 inputs) ===
        feats_forecast = build_forecast_features(feats)
        # Forecast inference (regime-aware)
        forecast = forecast_infer(feats_forecast, regime=neu.get("regime"))
        fusion = fusion_decision(neu, lgb, forecast=forecast)
        t1 = time.perf_counter()
        inference_time = t1 - t0

        # Direction for entry calculation based on final signal (BUY=BULL, SELL=BEAR)
        entry_dir = "BULL" if fusion.get("signal") == "BUY" else "BEAR"
        entry = entry_engine(close, atr_norm, entry_dir, neu["context_strength"], neu["regime"])
    except Exception as e:
        print(traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": f"Model error: {str(e)}"})

    # Logging
    log_signal(symbol, neu, lgb, fusion)

    # CSV Logging
    try:
        # Compose log data
        log_data = {
            "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "symbol": symbol,
            "buy_proba": fusion.get("buy_p", (lgb or {}).get("buy", "")),
            "sell_proba": fusion.get("sell_p", (lgb or {}).get("sell", "")),
            "diff": fusion.get("diff", ""),
            "regime": neu.get("regime", ""),
            "direction": neu.get("direction", ""),
            "context_strength": neu.get("context_strength", ""),
            "context_confidence": neu.get("context_confidence", ""),
            "bull_p": neu.get("context_probs", {}).get("bull", ""),
            "bear_p": neu.get("context_probs", {}).get("bear", ""),
            "side_p": neu.get("context_probs", {}).get("side", ""),
            "signal": fusion.get("signal", ""),
            "reason": fusion.get("reason", ""),
            "boost_on": "on" if neu.get("regime") in CONFIG.get("strong_regimes", []) else "off",
            "entry_zone": entry.get("entry_zone", ""),
            "sl": entry.get("sl", ""),
            "tp": entry.get("tp", ""),
            "risk": entry.get("risk", ""),
            "adx": feats.get("ADX", ""),
            "atr_norm": feats.get("ATR_norm", ""),
            "close": close,
            "inference_time": inference_time,
            # Forecast logging
            "forecast_vote": forecast.get("forecast_vote") if forecast else "",
            "p_tf": forecast.get("p_tf") if forecast else "",
            "p_lgb": forecast.get("p_lgb") if forecast else "",
            "vote_score": fusion.get("vote_score", ""),
            "neuron_vote": fusion.get("neuron_vote", ""),
            "lgb_vote": fusion.get("lgb_vote", "")
        }
        append_log(log_data)
    except Exception as e:
        print(f"⚠️ CSV log error: {e}")

    # -------- Normalize response --------
    response = {
        "symbol": symbol,
        "signal": fusion.get("signal", "NONE"),
        "reason": fusion.get("reason", ""),
        "BUY_proba": fusion.get("buy_p", (lgb or {}).get("buy", 0.0)),
        "SELL_proba": fusion.get("sell_p", (lgb or {}).get("sell", 0.0)),
        "entry_zone": entry.get("entry_zone", close),
        "sl": entry.get("sl", close - 3),
        "tp": entry.get("tp", close + 3),
        "risk": entry.get("risk", 1.0),
        "context": neu.get("context", ""),
        "context_confidence": neu.get("context_confidence", 0.0),
        "regime": neu.get("regime", ""),
        "context_probs": {
            "bull": neu.get("context_probs", {}).get("bull", 0.0),
            "bear": neu.get("context_probs", {}).get("bear", 0.0),
            "side": neu.get("context_probs", {}).get("side", 0.0),
        },
        # Forecast info for client
        "forecast_vote": forecast.get("forecast_vote") if forecast else None,
        "forecast_p_tf": forecast.get("p_tf") if forecast else None,
        "forecast_p_lgb": forecast.get("p_lgb") if forecast else None,
        "vote_score": fusion.get("vote_score", None),
        "neuron_vote": fusion.get("neuron_vote", None),
        "lgb_vote": fusion.get("lgb_vote", None),
        # Thêm kết quả dự báo Forecast và LGB mới cho EA
        "forecast_p": forecast.get("p_tf") if forecast else None,
        "lgb_new_p": forecast.get("p_lgb") if forecast else None,
    }

    # ================================
    # 🧠 Forecast Debug Diagnostics
    # ================================

    # Bổ sung kết quả forecast thực sự vào JSON phản hồi (ép float hoặc 0.5 mặc định)
    response["forecast_p_tf"] = float(forecast.get("p_tf", 0.5)) if forecast else 0.5
    response["forecast_p_lgb"] = float(forecast.get("p_lgb", 0.5)) if forecast else 0.5
    response["forecast_vote"]  = float(forecast.get("forecast_vote", 0.0)) if forecast else 0.0

    response = safe_cast(response)
    print(f"✅ Responding to EA: {response}")
    return JSONResponse(content=response)

# ===========================================================
# 4️⃣ Main process
# ===========================================================
def run_feedback_engine():
    if not Path(LOG_FILE).exists():
        print("❌ Log file not found:", LOG_FILE)
        return

    df_summary = analyze_logs(LOG_FILE)
    plot_regime_distribution(df_summary)

    # Đọc YAML hiện tại
    with open(YAML_FILE, "r") as f:
        base_cfg = yaml.safe_load(f)

    new_cfg = adjust_config(base_cfg, df_summary)
    print("\n⚠️ Tạm thời không lưu YAML tự động (chờ đủ dữ liệu).")
    # save_yaml(new_cfg, OUTPUT_FILE)




# ======================================================
# ▶️ Run
# ======================================================
if __name__ == "__main__":
    uvicorn.run("natron_v6:app", host="0.0.0.0", port=8890, reload=False)