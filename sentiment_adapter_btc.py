# ============================================
# 🧠 NATRON — Sentiment Fusion Layer v1 (FinBERT)
# ============================================
from transformers import pipeline
from newsapi import NewsApiClient
import time, requests, datetime, json

# --- cấu hình ---
API_KEY = "5ee12c1690f64573879e26ff1b2c3fbb"   # 👉 tạo key miễn phí tại https://newsapi.org
SERVER_URL = "http://localhost:8010/sentiment_update"

ASSETS = [
    '"Bitcoin price" OR "BTCUSD" OR "BTC price" OR "Bitcoin futures" OR "Spot Bitcoin"',
    '"Federal Reserve" AND "Bitcoin"',
    '"CPI" AND "Bitcoin"',
    '"Inflation" AND "Bitcoin"',
    '"ETF" AND "Bitcoin"',
    '"Crypto market" AND "Federal Reserve"',
]

FETCH_INTERVAL = 7200   # 15 phút

print("🚀 Natron Sentiment Adapter v1 khởi động...")

# --- load mô hình ---
finbert = pipeline("sentiment-analysis", model="yiyanghkust/finbert-tone")
newsapi = NewsApiClient(api_key=API_KEY)

def map_to_regime(title, sentiment):
    t = title.lower()
    if "etf" in t and sentiment < -0.4:
        return "BEAR_STRONG"
    if "inflation" in t and sentiment > 0.4:
        return "BULL_STRONG"
    if "recession" in t and sentiment < -0.4:
        return "BEAR_WEAK"
    if "rate cut" in t and sentiment > 0.4:
        return "BULL_WEAK"
    return None

def fetch_and_send():
    grand_total_score = 0
    grand_valid_count = 0
    grand_regime_hint = None

    for asset in ASSETS:
        print(f"\n🔍 Quét tin: {asset}")
        from datetime import timedelta
        now = datetime.datetime.utcnow()
        from_time = (now - timedelta(hours=48)).replace(microsecond=0).isoformat()
        articles = newsapi.get_everything(
            q=asset,
            language="en",
            sort_by="publishedAt",
            from_param=from_time,
            page_size=5
        )
        # articles = newsapi.get_everything(q=asset, language="en", sort_by="publishedAt", page_size=5)
        if not articles.get("articles"):
            continue

        total_score = 0
        valid_count = 0
        last_regime_hint = None

        blacklist = [
            "casino", "bonus", "gambling", "slot", "lottery",
            "tv", "movie", "show", "drama",
            "football", "nfl", "nba", "soccer",
            "gaming", "video game", "playstation", "nintendo"
        ]
        for a in articles["articles"]:
            # Bỏ qua tin không liên quan tài chính
            if any(bad in (a["title"] or "").lower() for bad in blacklist):
                continue
            text = (a["title"] or "") + " " + (a["description"] or "")
            if not text.strip(): continue

            s = finbert(text[:512])[0]
            score = s["score"] if s["label"] == "positive" else -s["score"]
            regime_hint = map_to_regime(a["title"], score)

            print(f"📰 {a['title'][:80]} → {score:.2f} | Regime hint: {regime_hint}")

            # --- Ghi log ra file CSV ---
            import csv
            import os
            csv_path = "/Users/macmini/Natron/News/sentiment_btc_log.csv"
            file_exists = os.path.isfile(csv_path)
            with open(csv_path, mode="a", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)
                if not file_exists:
                    writer.writerow(["timestamp", "symbol", "title", "sentiment", "regime_hint"])
                writer.writerow([
                    datetime.datetime.utcnow().isoformat(),
                    "BTCUSD",
                    a["title"][:200],
                    f"{score:.2f}",
                    regime_hint or ""
                ])
            total_score += score
            valid_count += 1
            if regime_hint:
                last_regime_hint = regime_hint

        grand_total_score += total_score
        grand_valid_count += valid_count
        if last_regime_hint:
            grand_regime_hint = last_regime_hint

    if grand_valid_count > 0:
        avg_sentiment = grand_total_score / grand_valid_count
        payload = {
            "symbol": "BTCUSD",
            "sentiment": avg_sentiment,
            "regime_hint": grand_regime_hint,
            "timestamp": datetime.datetime.utcnow().isoformat()
        }
        requests.post(SERVER_URL, json=payload)
        print(f"📊 Tổng hợp Sentiment BTCUSD: {avg_sentiment:.2f} | Regime: {grand_regime_hint}")

# --- vòng lặp chính ---
while True:
    try:
        fetch_and_send()
    except Exception as e:
        print("⚠️ Lỗi khi chạy sentiment adapter:", e)
    time.sleep(FETCH_INTERVAL)