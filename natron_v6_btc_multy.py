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


g_sentiment_score = 0.0
g_sentiment_regime = "UNKNOWN"

warnings.filterwarnings("ignore", message="enable_nested_tensor")
warnings.filterwarnings("ignore", message="X does not have valid feature names")
app = FastAPI(title="Natron V5 Server")

# ======================================================
# 1️⃣ Paths & Config
# ======================================================
MODEL_DIR   = "/Users/macmini/Natron/models_btc"
CONFIG_FILE = "/Users/macmini/Natron/configs/Natron_EntryStable_Config_BTC.yaml"

MODEL_PATH   = f"{MODEL_DIR}/natron_multi_regime_BTC.pt"
ENCODER_PATH = f"{MODEL_DIR}/regime_label_encoder_BTC.pkl"
SCALER_PATH  = f"{MODEL_DIR}/regime_scaler_BTC.pkl"
LGB_BUY_PATH  = f"{MODEL_DIR}/model_buy_LGB_ATR_BTC.pkl"
LGB_SELL_PATH = f"{MODEL_DIR}/model_sell_LGB_ATR.pkl"

# --- H1 model paths ---
MODEL_H1_DIR = "/Users/macmini/Natron/models_btc_h1"
MODEL_PATH_H1   = f"{MODEL_H1_DIR}/natron_multi_regime_h1.pt"
ENCODER_PATH_H1 = f"{MODEL_H1_DIR}/regime_label_encoder_h1.pkl"
SCALER_PATH_H1  = f"{MODEL_H1_DIR}/regime_scaler_h1.pkl"
LGB_BUY_PATH_H1  = f"{MODEL_H1_DIR}/model_buy_LGB_H1.pkl"
LGB_SELL_PATH_H1 = f"{MODEL_H1_DIR}/model_sell_LGB_H1.pkl"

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
    cfg.setdefault("entry_factor", 0.40)
    cfg.setdefault("sl_atr_mult", 1.20)
    cfg.setdefault("tp_atr_mult", 2.40)
    cfg.setdefault("min_context", 0.55)
    cfg.setdefault("allow_in_regimes", ["BULL_STRONG","BEAR_STRONG","BULL_WEAK","BEAR_WEAK"])
    cfg.setdefault("enable_ctx_boost", True)
    cfg.setdefault("ctx_boost_value", 0.10)
    cfg.setdefault("strong_regimes", ["BULL_STRONG","BEAR_STRONG"])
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

def load_neuron(model_path=MODEL_PATH, encoder_path=ENCODER_PATH, scaler_path=SCALER_PATH):
    try:
        print(f"⚙️ Device: {DEVICE}")
        le = joblib.load(encoder_path)
        scaler = joblib.load(scaler_path)
        model = RegimeTransformer(input_dim=len(FEATURES_NEURON), num_classes=len(le.classes_)).to(DEVICE)
        state = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state, strict=True)
        model.eval()
        print(f"✅ Loaded Neuron model + encoder + scaler from {model_path}")
        return model, le, scaler
    except Exception as e:
        print("❌ Neuron load error:", e)
        raise

# --- Main BTC Neuron ---
neuron, le, neuron_scaler = load_neuron()

# --- H1 Neuron ---
try:
    neuron_H1, le_H1, neuron_scaler_H1 = load_neuron(
        model_path=MODEL_PATH_H1,
        encoder_path=ENCODER_PATH_H1,
        scaler_path=SCALER_PATH_H1
    )
except Exception as e:
    print(f"❌ H1 Neuron load error: {e}")
    neuron_H1, le_H1, neuron_scaler_H1 = None, None, None
def get_h1_regime(feat: Dict[str, Any]) -> Dict[str, Any]:
    """Infer H1 regime using the H1 Neuron model."""
    if neuron_H1 is None or le_H1 is None or neuron_scaler_H1 is None:
        return {"regime": "UNKNOWN", "context_strength": 0.0, "direction": "UNKNOWN"}
    # Warmup to reduce first-call latency on MPS/CUDA
    if str(DEVICE) in ("mps", "cuda"):
        try:
            torch.manual_seed(0)
        except Exception:
            pass
    config = get_config()
    X = extract_block(feat, FEATURES_NEURON)
    x_np = neuron_scaler_H1.transform(X.to_numpy(dtype=np.float32))
    xt = torch.tensor(x_np, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        logits = neuron_H1(xt)
        # Use same adaptive calibration as neuron_infer
        if "ATR14" in feat and feat["ATR14"] > 0:
            atr_real = float(feat["ATR14"])
        else:
            atr_real = float(feat.get("ATR_norm", 0.001)) * float(feat.get("EMA_20", 2000))
        if atr_real < 5:
            T, power = 1.2, 1.0
        elif atr_real < 15:
            T, power = 1.6, 0.8
        elif atr_real < 25:
            T, power = 2.0, 0.65
        elif atr_real < 40:
            T, power = 2.6, 0.55
        else:
            T, power = 3.0, 0.45
        logits_temp = logits / T
        probs = torch.softmax(logits_temp, dim=1).cpu().numpy()[0]
        probs = np.power(probs, power)
        probs = np.clip(probs, 0.01, 0.90)
        probs = probs / np.sum(probs)
    classes = list(le_H1.classes_)
    proba_map = {f"proba_{cls}": float(p) for cls, p in zip(classes, probs)}
    bull_p = proba_map.get("proba_BULL_STRONG", 0.0) + proba_map.get("proba_BULL_WEAK", 0.0)
    bear_p = proba_map.get("proba_BEAR_STRONG", 0.0) + proba_map.get("proba_BEAR_WEAK", 0.0)
    ctx_strength = float(abs(bull_p - bear_p))
    direction = "BULL" if bull_p > bear_p else "BEAR"
    pred_label = classes[int(np.argmax(probs))]
    context = direction if ctx_strength >= config.get("min_context", 0.55) else "SIDE"
    return {
        "regime": pred_label,
        "direction": direction,
        "context": context,
        "context_strength": float(ctx_strength),
        "probs": proba_map
    }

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
        # --- Adaptive Calibration V2 theo ATR14 (USD thực tế) ---
        if "ATR14" in feat and feat["ATR14"] > 0:
            atr_real = float(feat["ATR14"])   # ✅ đọc trực tiếp ATR thật (USD)
        else:
            atr_real = float(feat.get("ATR_norm", 0.001)) * float(feat.get("EMA_20", 2000))

        # === Adaptive Temperature Scaling theo ATR14 (USD) ===
        if atr_real < 5:                 # ATR < 10 → êm, giữ cứng
            T, power = 1.2, 1.0
        elif atr_real < 15:               # ATR 10–20 → bình thường
            T, power = 1.6, 0.8
        elif atr_real < 25:               # ATR 20–35 → trung bình mạnh
            T, power = 2.0, 0.65
        elif atr_real < 40:               # ATR 35–60 → mạnh
            T, power = 2.6, 0.55
        else:                             # ATR > 60 → cực mạnh (mềm tối đa)
            T, power = 3.0, 0.45

        # === Áp dụng lên logits ===
        logits_temp = logits / T
        probs = torch.softmax(logits_temp, dim=1).cpu().numpy()[0]
        probs = np.power(probs, power)
        probs = np.clip(probs, 0.01, 0.90)
        probs = probs / np.sum(probs)

        print(f"[AdaptiveCalib V2] ATR14={atr_real:.2f} USD | T={T:.2f} | power={power:.2f} | "
              f"Probs={np.round(probs,3)}")

        # --- Temperature + Isotonic Calibration Hybrid ---
        # (giữ lại calibration cũ để tương thích, nhưng log dùng T của Adaptive Calibration)
        logits_temp_old = logits / T
        probs_old = torch.softmax(logits_temp_old, dim=1).cpu().numpy()[0]

        # --- Isotonic-like Linear Adjustment ---
        probs_old = np.power(probs_old, 0.7)        # làm mềm phân phối
        probs_old = probs_old / np.sum(probs_old)   # chuẩn hóa lại
        probs_old = np.clip(probs_old, 0.02, 0.90)  # chặn xác suất cực trị
        probs_old = probs_old / np.sum(probs_old)   # normalize lần nữa

        print(f"[Calibration] Raw={np.round(torch.softmax(logits, dim=1).cpu().numpy()[0],3)} | "
              f"Scaled={np.round(probs_old,3)} (T={T})")
    classes = list(le.classes_)
    proba_map = {f"proba_{cls}": float(p) for cls, p in zip(classes, probs)}

    # aggregate by direction
    bull_p = proba_map.get("proba_BULL_STRONG", 0.0) + proba_map.get("proba_BULL_WEAK", 0.0)
    bear_p = proba_map.get("proba_BEAR_STRONG", 0.0) + proba_map.get("proba_BEAR_WEAK", 0.0)
    side_p = proba_map.get("proba_RANGE", 0.0) + proba_map.get("proba_VOLATILE", 0.0)

    ctx_strength = float(abs(bull_p - bear_p))
    direction = "BULL" if bull_p > bear_p else "BEAR"
    pred_label = classes[int(np.argmax(probs))]

    # === Smart Regime Switch Enhancement (Natron V5.1) ===
    base_min_ctx = config.get("min_context", 0.55)
    ema20 = feat.get("EMA_20", 0)
    ema50 = feat.get("EMA_50", 0)
    rsi = feat.get("RSI", 50)
    ob_bear = feat.get("OB_strength_bear", 0.0)
    sweep_up = feat.get("sweep_up", 0)
    sweep_down = feat.get("sweep_down", 0)

    # --- Tự động điều chỉnh ngưỡng nhạy theo điều kiện thị trường ---
    dynamic_reason = []
    if ema20 > ema50 and rsi > 55:
        base_min_ctx -= 0.07
        dynamic_reason.append("EMA_cross_up + RSI>55")

    if ob_bear < 0.3:
        base_min_ctx -= 0.05
        dynamic_reason.append("weak_OB_bear")

    if sweep_up == 1:
        base_min_ctx -= 0.05
        dynamic_reason.append("sweep_up_detected")

    # Giới hạn tối thiểu để tránh quá nhạy
    base_min_ctx = max(base_min_ctx, 0.45)

    # --- Re-evaluate context dựa trên ngưỡng động ---
    context = direction if ctx_strength >= base_min_ctx else "SIDE"

    # Log debug chi tiết
    print(f"[SmartRegimeSwitch] base_min_ctx={base_min_ctx:.2f} | ctx_strength={ctx_strength:.3f} "
          f"| EMA20={ema20:.1f} | EMA50={ema50:.1f} | RSI={rsi:.1f} | OB_bear={ob_bear:.2f} | sweep_up={sweep_up} | "
          f"reason={','.join(dynamic_reason) if dynamic_reason else 'none'}")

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

def lgb_infer(feat: Dict[str, Any]) -> Dict[str, float]:
    if (lgb_buy is None) or (lgb_sell is None):
        return {"buy": None, "sell": None}
    X = extract_block(feat, FEATURES_LGB)
    pb = float(lgb_buy.predict_proba(X)[0][1])
    ps = float(lgb_sell.predict_proba(X)[0][1])

    # --- Adaptive Calibration cho LGB ---
    def calibrate_lgb_probs(pb, ps, atr_real):
        if atr_real < 5:
            T, power = 1.2, 1.0
        elif atr_real < 15:
            T, power = 1.6, 0.8
        elif atr_real < 25:
            T, power = 2.0, 0.65
        elif atr_real < 40:
            T, power = 2.6, 0.55
        else:
            T, power = 3.0, 0.45

        raw = np.array([pb, ps])
        probs = raw / np.sum(raw)
        probs = np.power(probs, power)
        probs = np.clip(probs, 0.05, 0.95)
        probs = probs / np.sum(probs)
        print(f"[LGB Calib] ATR14={atr_real:.2f} | T={T:.2f} | p={power:.2f} | pb={probs[0]:.3f} | ps={probs[1]:.3f}")
        return float(probs[0]), float(probs[1])

    atr_real = float(feat.get("ATR14", 0.0))
    pb, ps = calibrate_lgb_probs(pb, ps, atr_real)

    return {"buy": pb, "sell": ps}

# ======================================================
# 7️⃣ Fusion Logic: Natron + LGB
# ======================================================
def fusion_decision(neu: Dict[str, Any], lgb: Dict[str, float], forecast: Dict[str, float] = None, h1_ctx: Dict[str, Any] = None) -> Dict[str, Any]:
    config = get_config()
    # --- Context Strength Filter ---
    if neu.get("context_strength", 0.0) < config.get("min_context", 0.55):
        print(f"⛔ Context yếu ({neu.get('context_strength', 0.0):.3f} < {config.get('min_context', 0.55):.2f}) — bỏ qua tín hiệu.")
        return {
            "signal": "NONE",
            "reason": "weak_context",
            "buy_p": lgb.get("buy", 0.0),
            "sell_p": lgb.get("sell", 0.0),
            "diff": abs(lgb.get("buy", 0.0) - lgb.get("sell", 0.0))
        }
    pb, ps = lgb.get("buy"), lgb.get("sell")
    # --- Forecast-weighted vote (optional) ---
    forecast_up = forecast.get("up", 0.0) if forecast else 0.0
    forecast_down = forecast.get("down", 0.0) if forecast else 0.0

    vote_lgb = pb - ps
    vote_ctx = neu["context_probs"]["bull"] - neu["context_probs"]["bear"]
    vote_fc  = forecast_up - forecast_down

    # Final blended vote (10% forecast)
    final_vote = 0.45 * vote_lgb + 0.45 * vote_ctx + 0.10 * vote_fc
    print(f"[VoteFusion] LGB={vote_lgb:.3f} | Ctx={vote_ctx:.3f} | Forecast={vote_fc:.3f} | FinalVote={final_vote:.3f}")

    if pb is None or ps is None:
        return {"signal": "NONE", "reason": "no_lgb", "buy_p": 0.0, "sell_p": 0.0, "diff": 0.0}

    diff = float(abs(pb - ps))

    # --- New unified vote logic (with forecast weighting) ---
    signal, reason = "NONE", "filter"
    if abs(final_vote) < 0.10:
        signal, reason = "NONE", "low_confidence"
    elif final_vote > 0:
        signal, reason = "BUY", "forecast_weighted_bull"
    else:
        signal, reason = "SELL", "forecast_weighted_bear"

    # --- H1 regime filter ---
    if h1_ctx is not None and h1_ctx.get("regime") not in ("UNKNOWN", None):
        h1_regime = str(h1_ctx.get("regime", "")).upper()
        # Map H1 regime to direction
        if h1_regime.startswith("BULL"):
            h1_dir = "BULL"
        elif h1_regime.startswith("BEAR"):
            h1_dir = "BEAR"
        else:
            h1_dir = None
        # Apply filter only if H1 is strong/weak bull/bear
        if h1_dir == "BULL" and signal == "SELL":
            print("⚠️ Signal trái xu hướng H1 (H1 regime BULL, signal SELL) → filter")
            signal, reason = "NONE", "filtered_by_H1"
        elif h1_dir == "BEAR" and signal == "BUY":
            print("⚠️ Signal trái xu hướng H1 (H1 regime BEAR, signal BUY) → filter")
            signal, reason = "NONE", "filtered_by_H1"

    return {"signal": signal, "reason": reason, "buy_p": float(pb), "sell_p": float(ps), "diff": diff}

# ======================================================
# 8️⃣ Entry Engine (ATR-based)
# ======================================================
def entry_engine(close: float, atr_norm: float, direction: str, ctx: float, regime: str, atr_real: float = None):
    config = get_config()

    # --- Ưu tiên ATR thực ---
    atr_abs = float(atr_real) if atr_real and atr_real > 0 else float(atr_norm) * float(close)
    if atr_abs < 10:
        atr_abs = 500.0  # fallback BTC dao động trung bình

    # --- Dùng config nếu có, fallback giá trị mặc định bạn muốn ---
    ef = float(config.get("entry_factor", 1.2))
    sl_mult = float(config.get("sl_atr_mult", 2.0))
    tp_mult = float(config.get("tp_atr_mult", 4.0))

    if direction == "BULL":
        entry = close - ef * atr_abs
        sl    = entry - sl_mult * atr_abs
        tp    = entry + tp_mult * atr_abs
    elif direction == "BEAR":
        entry = close + ef * atr_abs
        sl    = entry + sl_mult * atr_abs
        tp    = entry - tp_mult * atr_abs
    else:
        return {"entry_zone": None, "sl": None, "tp": None, "risk": 0.0, "note": "no_direction"}

    risk = 1.0
    return {
        "entry_zone": float(round(entry, 2)),
        "sl": float(round(sl, 2)),
        "tp": float(round(tp, 2)),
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
    symbol = payload.get("symbol", "BTCUSD")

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
        # --- Run H1 inference in parallel ---
        h1_ctx = get_h1_regime(feats)
        neu = neuron_infer(feats)
        lgb = lgb_infer(feats)
        forecast = {
            "up": (lgb.get("buy", 0.0) + neu["context_probs"]["bull"]) / 2,
            "down": (lgb.get("sell", 0.0) + neu["context_probs"]["bear"]) / 2
        }
        fusion = fusion_decision(neu, lgb, forecast, h1_ctx=h1_ctx)
        t1 = time.perf_counter()
        inference_time = t1 - t0

        # Direction for entry calculation based on final signal (BUY=BULL, SELL=BEAR)
        entry_dir = "BULL" if fusion.get("signal") == "BUY" else "BEAR"
        atr_real = feats.get("ATR14", 0.0)
        entry = entry_engine(close, atr_norm, entry_dir, neu["context_strength"], neu["regime"], atr_real=atr_real)

        # --- Forecast logic (dự đoán xu hướng tăng/giảm) ---
        forecast_up = (fusion.get("buy_p", 0.0) + neu["context_probs"]["bull"]) / 2
        forecast_down = (fusion.get("sell_p", 0.0) + neu["context_probs"]["bear"]) / 2
        forecast_vote = forecast_up - forecast_down
        forecast_dir = "UP" if forecast_vote > 0 else "DOWN"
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
            "inference_time": inference_time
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
        "entry_zone": float(entry.get("entry_zone") or close),
        "sl": float(entry.get("sl") or close - 3),
        "tp": float(entry.get("tp") or close + 3),
        "risk": float(entry.get("risk") or 1.0),
        "context": neu.get("context", ""),
        "context_confidence": neu.get("context_confidence", 0.0),
        "regime": neu.get("regime", ""),
        "context_probs": {
            "bull": neu.get("context_probs", {}).get("bull", 0.0),
            "bear": neu.get("context_probs", {}).get("bear", 0.0),
            "side": neu.get("context_probs", {}).get("side", 0.0),
        },
        "forecast_p_up": forecast_up,
        "forecast_p_down": forecast_down,
        "forecast_vote": forecast_vote,
        "forecast_direction": forecast_dir,
        # --- H1 context output ---
        "H1_regime": h1_ctx.get("regime", "") if h1_ctx else "",
        "H1_context_strength": h1_ctx.get("context_strength", 0.0) if h1_ctx else 0.0,
        "H1_direction": h1_ctx.get("direction", "") if h1_ctx else "",
    }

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


@app.post("/sentiment_update")
def sentiment_update(data: dict):
    global g_sentiment_score, g_sentiment_regime

    sentiment = data.get("sentiment", 0)
    regime_hint = data.get("regime_hint", "")
    symbol = data.get("symbol", "")
    g_sentiment_score = sentiment
    g_sentiment_regime = regime_hint or "UNKNOWN"

    print(f"🧩 Sentiment update → {symbol} | score={sentiment:.2f} | regime_hint={regime_hint}")

    if abs(sentiment) > 0.5 and regime_hint:
        print(f"⚙️ Áp dụng Regime gợi ý: {regime_hint}")
    return {"status": "ok"}



# ======================================================
# ▶️ Run
# ======================================================
if __name__ == "__main__":
    uvicorn.run("natron_v5_btc:app", host="0.0.0.0", port=8010, reload=False)