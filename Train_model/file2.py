import pandas as pd
import pandas_ta as ta

# === 1️⃣ Đọc file ===
df = pd.read_csv("/Users/macmini/Natron/Train_model/btcusdt_forecast_merged.csv", sep=None, engine="python")

# Nếu bị gộp 1 cột
if df.shape[1] == 1:
    df = df[df.columns[0]].str.split(";", expand=True)
    if df.shape[1] >= 8:
        expected_cols = ["time", "open", "high", "low", "close", "tick_volume", "symbol", "timeframe"]
        df.columns = expected_cols + list(df.columns[len(expected_cols):])
        df = df.iloc[1:].reset_index(drop=True)  # loại bỏ hàng tiêu đề thừa
    print(f"⚙️ Đã tách {df.shape[1]} cột từ file CSV")

# === 2️⃣ Chuyển định dạng số ===
for col in ["open", "high", "low", "close"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# === 3️⃣ Tính các chỉ báo kỹ thuật ===
df["EMA_20"] = ta.ema(df["close"], length=20)
df["EMA_50"] = ta.ema(df["close"], length=50)
df["ATR14"] = ta.atr(df["high"], df["low"], df["close"], length=14)
df["ADX"] = ta.adx(df["high"], df["low"], df["close"], length=14)["ADX_14"]

# === 4️⃣ Gán nhãn Regime (multi-class) ===
def detect_regime(row, atr_thresh=80):
    ema_diff = (row["EMA_20"] - row["EMA_50"]) / row["EMA_50"] if row["EMA_50"] != 0 else 0

    if row["ATR14"] > atr_thresh:
        return "VOLATILE"
    elif abs(ema_diff) < 0.002:
        return "RANGE"
    elif row["EMA_20"] > row["EMA_50"]:
        return "BULL_STRONG" if row["ADX"] > 25 else "BULL_WEAK"
    elif row["EMA_20"] < row["EMA_50"]:
        return "BEAR_STRONG" if row["ADX"] > 25 else "BEAR_WEAK"
    else:
        return "UNKNOWN"

df["regime"] = df.apply(detect_regime, axis=1)

# === 5️⃣ Lưu file mới ===
df = df.fillna(0)
save_path = "/Users/macmini/Natron/Train_model/btcusdt_forecast_merged_fixed.csv"
df.to_csv(save_path, index=False)

# === 6️⃣ Thống kê nhanh ===
print("✅ Đã lưu file:", save_path)
print("📊 Regime distribution:")
print(df["regime"].value_counts(normalize=True).round(3))