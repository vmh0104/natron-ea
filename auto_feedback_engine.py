import pandas as pd
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

LOG_FILE = "logs/natron_predictions.csv"
YAML_FILE = "configs/Natron_EntryStable_Config.yaml"
OUTPUT_FILE = "configs/Natron_EntryStable_Config_auto.yaml"
SUMMARY_FILE = "logs/feedback_summary.csv"

# ===========================================================
# 1️⃣ Đọc log và thống kê cơ bản
# ===========================================================
def analyze_logs(log_path: str):
    df = pd.read_csv(log_path)
    # Chuẩn hóa & lọc
    df = df.dropna(subset=["regime", "signal"])
    df["regime"] = df["regime"].astype(str).str.strip().str.upper()

    # Cột mặc định nếu thiếu
    for col, default in [
        ("buy_proba", np.nan),
        ("sell_proba", np.nan),
        ("context_strength", np.nan),
        ("context_confidence", np.nan),
        ("risk", np.nan),
        ("forecast_vote", np.nan),
    ]:
        if col not in df.columns:
            df[col] = default

    # winrate: ưu tiên result_pnl, sau đó tp_hit nếu có
    if "result_pnl" in df.columns:
        df["win"] = (df["result_pnl"] > 0).astype(int)
    elif "tp_hit" in df.columns:
        df["win"] = df["tp_hit"].astype(int)
    else:
        df["win"] = np.nan

    # reversal_warning rate (nếu có)
    if "reversal_warning" in df.columns:
        df["reversal_warning"] = df["reversal_warning"].fillna(False).astype(bool)
    else:
        df["reversal_warning"] = False

    total = len(df)

    # Thống kê theo regime
    summary = (
        df.groupby("regime")
          .agg(
              buy_proba=("buy_proba", "mean"),
              sell_proba=("sell_proba", "mean"),
              context_strength=("context_strength", "mean"),
              context_confidence=("context_confidence", "mean"),
              forecast_vote=("forecast_vote", "mean"),
              risk=("risk", "mean"),
              winrate=("win", "mean"),
              count=("signal", "count"),
              rev_warn_rate=("reversal_warning", "mean"),
          )
          .sort_values("count", ascending=False)
    )
    # Chuẩn hóa
    summary["winrate"] = summary["winrate"].fillna(0) * 100.0
    summary["prop"] = summary["count"] / max(total, 1)

    print("\n📊 Regime Performance Summary:")
    print(summary)

    # Lưu CSV
    summary.to_csv(SUMMARY_FILE)
    print(f"\n🧾 Summary saved to {SUMMARY_FILE}")
    return summary

def plot_regime_distribution(df_summary: pd.DataFrame):
    # Biểu đồ phân phối số lượng
    plt.figure(figsize=(9, 4))
    plt.bar(df_summary.index, df_summary["count"])
    plt.title("📈 Regime Distribution (Natron V5.1)", fontsize=13)
    plt.xlabel("Regime Type")
    plt.ylabel("Signal Count")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("logs/regime_distribution.png")
    print("📊 Saved chart: logs/regime_distribution.png")

    # Biểu đồ winrate & context_strength
    if "winrate" in df_summary.columns and "context_strength" in df_summary.columns:
        plt.figure(figsize=(9, 4))
        x = np.arange(len(df_summary.index))
        width = 0.35
        plt.bar(x - width/2, df_summary["winrate"], width, label="winrate (%)")
        plt.bar(x + width/2, df_summary["context_strength"] * 100, width, label="context_strength x100")
        plt.xticks(x, df_summary.index, rotation=0)
        plt.legend()
        plt.title("🏁 Winrate vs Context Strength by Regime", fontsize=13)
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig("logs/winrate_vs_context.png")
        print("📊 Saved chart: logs/winrate_vs_context.png")


# ===========================================================
# 2️⃣ Logic tinh chỉnh tự động
# ===========================================================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def adjust_config(base_cfg: dict, stats: pd.DataFrame):
    cfg = base_cfg.copy()

    if stats is None or stats.empty:
        # Không có số liệu → dùng mặc định nhẹ
        cfg.setdefault("entry_factor", 0.4)
        cfg.setdefault("sl_atr_mult", 1.2)
        cfg.setdefault("tp_atr_mult", 2.4)
        cfg.setdefault("min_context", 0.50)
        cfg["risk_adjust_mode"] = "defensive"
        cfg["last_auto_update"] = pd.Timestamp.now().isoformat()
        return cfg

    # --- Tổng quan toàn cục ---
    avg_ctx = float(stats["context_strength"].mean())
    avg_conf = float(stats["context_confidence"].mean())
    avg_win = float(stats["winrate"].mean())  # đã là %
    avg_vote = float(stats["forecast_vote"].mean()) if "forecast_vote" in stats.columns else 0.0

    total_prop = stats["prop"] if "prop" in stats.columns else stats["count"] / stats["count"].sum()
    prop_volatile = float(total_prop.get("VOLATILE", 0.0))
    prop_range = float(total_prop.get("RANGE", 0.0))

    strong_regimes = stats.index[stats["context_confidence"] >= 0.8].tolist()
    weak_regimes = stats.index[stats["context_confidence"] < 0.8].tolist()

    print(f"\n🧩 Avg Context Strength = {avg_ctx:.3f} | Avg Winrate = {avg_win:.1f}% | Avg Vote = {avg_vote:.3f}")
    print(f"💪 Strong Regimes = {strong_regimes}")
    print(f"⚠️ Weak Regimes = {weak_regimes}")
    print(f"🌪 Volatile Prop = {prop_volatile:.2f} | Range Prop = {prop_range:.2f}")

    # --- Gợi ý ngưỡng context tối thiểu (HỌC TỰ ĐỘNG) ---
    # min_context dao động 0.40–0.85 theo sức mạnh context trung bình
    learned_min_ctx = clamp(0.40 + 0.30 * avg_ctx, 0.40, 0.85)

    # --- Risk cơ sở theo winrate (0.3–1.2) ---
    # 50% → ~0.8 ; 35% → ~0.5 ; 65% → ~1.0
    base_risk = clamp(0.3 + (avg_win - 35.0) / 50.0, 0.3, 1.2)

    # --- Entry factor & TP/SL ---
    ef = float(cfg.get("entry_factor", 0.4))
    slx = float(cfg.get("sl_atr_mult", 1.2))
    tpx = float(cfg.get("tp_atr_mult", 2.4))

    # Nếu thị trường nhiễu (VOL/RANGE cao) → bảo thủ hơn
    if prop_volatile + prop_range > 0.35:
        ef *= 0.9
        slx *= 1.1
        cfg_mode = "defensive"
    else:
        tpx *= 1.05
        cfg_mode = "aggressive"

    # Nếu forecast_vote trung bình thấp → giảm ef thêm nhẹ
    if abs(avg_vote) < 0.08:
        ef *= 0.95

    # Áp tiêu chuẩn H1 (swing) vs M15 (scalp) nếu user dùng file H1
    # Nếu file YAML hiện có trường 'timeframe' == 'H1' thì kéo TP xa hơn
    tf = str(cfg.get("timeframe", "")).upper()
    if tf == "H1":
        tpx *= 1.15  # TP xa hơn cho swing
        slx *= 1.05  # SL nhỉnh hơn một chút

    # Ghi lại các giá trị đã học
    cfg["min_context"] = round(learned_min_ctx, 2)
    cfg["entry_factor"] = round(ef, 3)
    cfg["sl_atr_mult"] = round(slx, 3)
    cfg["tp_atr_mult"] = round(tpx, 3)
    cfg["risk"] = round(base_risk, 3)
    cfg["risk_adjust_mode"] = cfg_mode

    # --- Tạo regime_overrides theo thống kê ---
    overrides = {}
    for reg, row in stats.iterrows():
        r_ctx = float(row.get("context_strength", np.nan))
        r_conf = float(row.get("context_confidence", np.nan))
        r_win = float(row.get("winrate", 0.0))
        r_prop = float(row.get("prop", 0.0))
        r_rev = float(row.get("rev_warn_rate", 0.0))

        # min_context riêng cho regime: bám theo sức mạnh thực tế
        r_min_ctx = clamp(0.35 + 0.35 * (0.0 if np.isnan(r_ctx) else r_ctx), 0.35, 0.85)

        # risk riêng: theo winrate và cảnh báo đảo chiều
        r_risk = clamp(base_risk * (0.9 + (r_win - avg_win) / 100.0), 0.2, 1.3)
        if r_rev > 0.25:
            r_risk = max(0.2, r_risk * 0.85)

        overrides[reg] = {
            "min_context": round(r_min_ctx, 2),
            "risk": round(r_risk, 3),
            "prop": round(r_prop, 3),
            "winrate": round(r_win, 1),
        }

    cfg["regime_overrides"] = overrides
    cfg["strong_regimes"] = strong_regimes
    cfg["weak_regimes"] = weak_regimes
    cfg["last_auto_update"] = pd.Timestamp.now().isoformat()

    return cfg


def run_feedback_engine():
    """
    Wrapper to run the full Auto Feedback pipeline.
    Uses module-level constants:
      - LOG_FILE, YAML_FILE, OUTPUT_FILE
    Steps:
      1) Analyze logs and save summary CSV (+ optional chart)
      2) Load base YAML config (if present)
      3) Adjust config based on stats
      4) Save updated YAML to OUTPUT_FILE
    """
    try:
        # 1) Analyze logs
        log_path = Path(LOG_FILE)
        if not log_path.exists():
            print(f"❌ Log file not found: {log_path}")
            return
        stats = analyze_logs(str(log_path))

        # Optional: plot regime distribution chart
        try:
            if isinstance(stats, pd.DataFrame) and not stats.empty:
                plot_regime_distribution(stats)
        except Exception as e_plot:
            print(f"⚠️ Plotting skipped due to error: {e_plot}")

        # 2) Load base YAML config (if exists)
        base_cfg = {}
        yaml_path = Path(YAML_FILE)
        if yaml_path.exists():
            try:
                with open(yaml_path, "r") as f:
                    loaded = yaml.safe_load(f)
                    if isinstance(loaded, dict):
                        base_cfg = loaded
                    else:
                        print("⚠️ YAML content is not a dict — using empty base config.")
            except Exception as e_yaml:
                print(f"⚠️ Failed to read YAML config: {e_yaml} — using empty base config.")
        else:
            print(f"⚠️ YAML base config not found: {yaml_path} — using empty base config.")

        # 3) Adjust configuration
        try:
            new_cfg = adjust_config(base_cfg, stats)
            print(f"🔧 Learned knobs → min_context={new_cfg.get('min_context')}, entry_factor={new_cfg.get('entry_factor')}, sl_x={new_cfg.get('sl_atr_mult')}, tp_x={new_cfg.get('tp_atr_mult')}, risk={new_cfg.get('risk')} ({new_cfg.get('risk_adjust_mode')})")
        except Exception as e_adj:
            print(f"❌ adjust_config failed: {e_adj}")
            return

        # 4) Save updated YAML
        out_path = Path(OUTPUT_FILE)
        try:
            save_yaml(new_cfg, str(out_path))
        except Exception as e_save:
            print(f"❌ Failed to save YAML to {out_path}: {e_save}")
            return

        print("\n✅ Auto Feedback Engine completed successfully.")
    except Exception as e:
        print(f"❌ run_feedback_engine crashed: {e}")
# ===========================================================
# 🤖 Natron Auto Feedback Engine (G7.2)
# ===========================================================
# - Đọc log natron_predictions.csv
# - Phân tích hiệu suất theo regime, context, signal
# - Cập nhật YAML cấu hình EntryStable_Config.yaml
# ===========================================================


# ===========================================================
# 3️⃣ Lưu YAML mới
# ===========================================================
def save_yaml(cfg: dict, path: str):
    with open(path, "w") as f:
        yaml.dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"\n✅ Auto Feedback YAML saved to {path}")



if __name__ == "__main__":
    run_feedback_engine()