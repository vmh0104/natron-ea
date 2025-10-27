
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

import pandas as pd
import yaml
from pathlib import Path
import matplotlib.pyplot as plt

LOG_FILE = "logs/natron_predictions.csv"
YAML_FILE = "configs/Natron_EntryStable_Config.yaml"
OUTPUT_FILE = "configs/Natron_EntryStable_Config_auto.yaml"
SUMMARY_FILE = "logs/feedback_summary.csv"

# ===========================================================
# 1️⃣ Đọc log và thống kê cơ bản
# ===========================================================
def analyze_logs(log_path: str):
    df = pd.read_csv(log_path)
    df = df.dropna(subset=["regime", "signal"])
    df["regime"] = df["regime"].str.strip().str.upper()

    # Nếu có result_pnl hoặc tp_hit thì tính winrate
    if "result_pnl" in df.columns:
        df["win"] = (df["result_pnl"] > 0).astype(int)
    elif "tp_hit" in df.columns:
        df["win"] = df["tp_hit"].astype(int)
    else:
        df["win"] = None

    # Thống kê theo regime
    summary = df.groupby("regime").agg({
        "buy_proba": "mean",
        "sell_proba": "mean",
        "context_strength": "mean",
        "context_confidence": "mean",
        "risk": "mean",
        "win": "mean",
        "signal": "count"
    }).rename(columns={"signal": "count", "win": "winrate"}).sort_values("count", ascending=False)

    summary["winrate"] = summary["winrate"].fillna(0) * 100
    print("\n📊 Regime Performance Summary:")
    print(summary)

    summary.to_csv(SUMMARY_FILE)
    print(f"\n🧾 Summary saved to {SUMMARY_FILE}")
    return summary

def plot_regime_distribution(df_summary: pd.DataFrame):
    plt.figure(figsize=(8, 4))
    plt.bar(df_summary.index, df_summary["count"], color="deepskyblue")
    plt.title("📈 Regime Distribution (Natron V5.1)", fontsize=13)
    plt.xlabel("Regime Type")
    plt.ylabel("Signal Count")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("logs/regime_distribution.png")
    print("📊 Saved chart: logs/regime_distribution.png")


# ===========================================================
# 2️⃣ Logic tinh chỉnh tự động
# ===========================================================
def adjust_config(base_cfg: dict, stats: pd.DataFrame):
    cfg = base_cfg.copy()

    avg_ctx = stats["context_strength"].mean()
    strong_regimes = stats.index[stats["context_confidence"] >= 0.8].tolist()
    weak_regimes = stats.index[stats["context_confidence"] < 0.8].tolist()

    print(f"\n🧩 Avg Context Strength = {avg_ctx:.3f}")
    print(f"💪 Strong Regimes = {strong_regimes}")
    print(f"⚠️ Weak Regimes = {weak_regimes}")

    # Giảm risk khi weak regimes chiếm đa số
    if len(weak_regimes) > len(strong_regimes):
        cfg["entry_factor"] = round(cfg.get("entry_factor", 0.4) * 0.9, 3)
        cfg["sl_atr_mult"] = round(cfg.get("sl_atr_mult", 1.2) * 1.1, 3)
        cfg["risk_adjust_mode"] = "defensive"
    else:
        cfg["entry_factor"] = round(cfg.get("entry_factor", 0.4) * 1.1, 3)
        cfg["tp_atr_mult"] = round(cfg.get("tp_atr_mult", 2.4) * 1.1, 3)
        cfg["risk_adjust_mode"] = "aggressive"

    cfg["strong_regimes"] = strong_regimes
    cfg["weak_regimes"] = weak_regimes
    cfg["last_auto_update"] = pd.Timestamp.now().isoformat()

    return cfg


# ===========================================================
# 3️⃣ Lưu YAML mới
# ===========================================================
def save_yaml(cfg: dict, path: str):
    with open(path, "w") as f:
        yaml.dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"\n✅ Auto Feedback YAML saved to {path}")



if __name__ == "__main__":
    run_feedback_engine()