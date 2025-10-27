# natron-ea
AI trading EA (MQL5 client + Natron server pipeline)

# 🧠 Natron-EA — AI Trading Automation System

**Natron-EA** là hệ thống giao dịch tự động ứng dụng trí tuệ nhân tạo, kết hợp giữa **client MQL5 (EA)** và **Natron Server Pipeline (Python)**.  
Hệ thống được thiết kế để hoạt động đa khung thời gian (M15 + H1), tự động nhận diện thị trường, chọn chiến lược, điều chỉnh ngưỡng và học lại từ dữ liệu giao dịch thực tế.

---

## ⚙️ Cấu trúc tổng thể

```
Natron-EA/
├── natron_server_v5.py          # Máy chủ xử lý logic AI (Python)
├── natron_v5_btc_h1.py          # Mô hình dự báo H1 (Regime + LGB + Forecast Head)
├── auto_feedback_engine.py      # Bộ học tự động (Adaptive Feedback Engine)
├── configs/                     # Cấu hình YAML cho từng symbol/timeframe
├── models_btc_h1/               # Trọng số mô hình (pkl, pt)
├── logs/                        # Lưu log tín hiệu & thống kê
└── MQL5_EA/                     # EA client (MQL5) gửi JSON & nhận tín hiệu từ server
```

---

## 🔍 Các thành phần chính

### 1. **MQL5 Client (EA)**
- Thu thập dữ liệu giá, chỉ báo, market profile, order block, killzone...
- Sinh **JSON M15 và H1** gửi lên Natron server qua REST API.
- Nhận tín hiệu phản hồi gồm:
  - Signal (`BUY`, `SELL`, `NONE`)
  - Entry Zone / Stop Loss / Take Profit
  - Context (Bull / Bear / Side)
  - Regime (BULL_STRONG, BEAR_WEAK, v.v.)
  - Forecast probability & confidence
- EA tự động:
  - Mở lệnh limit đúng logic (BuyLimit hoặc SellLimit).
  - Theo dõi vùng EntryZone realtime.
  - Quản lý trailing stop và hủy lệnh nếu lệch xa.
  - Hiển thị Dashboard theo dõi tín hiệu và trạng thái thị trường.

---

### 2. **Natron Server (Python)**
- Nhận JSON từ EA → chuyển đổi thành vector đặc trưng (feature vector).
- Gồm 3 mô hình AI chính:
  1. **Regime Transformer (6 lớp)** → nhận diện trạng thái thị trường:
     - BULL_STRONG, BULL_WEAK, BEAR_STRONG, BEAR_WEAK, RANGE, VOLATILE
  2. **LGB Classifier (Buy/Sell)** → tính xác suất hướng tăng / giảm.
  3. **Forecast Head** → dự báo xác suất tăng/giảm của nến kế tiếp.
- Kết hợp 3 tầng dự đoán qua **Vote Fusion Engine**, hiệu chỉnh bởi:
  - Confidence Calibration (Temperature Scaling)
  - Context Strength Scoring
  - Dynamic Thresholding theo từng regime

---

### 3. **Realtime Execution Layer**
- Theo dõi giá realtime (MT5 socket hoặc API).
- Khi giá chạm Entry Zone → khớp lệnh.
- Trailing Stop tự động khi đạt ngưỡng.
- Tạm dừng giao dịch khi biến động (ATR spike hoặc regime đảo chiều).

---

### 4. **Adaptive Feedback Engine (Auto Feedback)**
- Đọc file log (`natron_predictions.csv`).
- Phân tích hiệu suất theo **regime, context, signal**.
- Học tự động các tham số mới:
  - `min_context` — ngưỡng context tối thiểu để kích hoạt tín hiệu.
  - `entry_factor` — độ sâu hồi ATR để vào lệnh.
  - `sl_atr_mult` / `tp_atr_mult` — tỷ lệ ATR cho SL/TP.
  - `risk` — mức rủi ro tự điều chỉnh.
- Ghi kết quả vào `configs/Natron_EntryStable_Config_auto.yaml`
- Vẽ biểu đồ thống kê: winrate, context strength, regime distribution.

---

### 5. **Multi-Timeframe Integration**
- M15 → cung cấp tín hiệu ngắn hạn (entry & micro-context).
- H1 → xác định hướng trend, regime và filter tín hiệu nhiễu.
- EA kết hợp 2 luồng JSON:
  - Nếu M15 tín hiệu ngược hướng H1 trend → cảnh báo hoặc hủy lệnh.
  - Nếu đồng hướng → tăng trọng số entry (boost mode).

---

### 6. **Logging & Learning**
- Toàn bộ tín hiệu (Buy/Sell/None) và thông số context được ghi lại.
- File log được phân tích định kỳ để:
  - Điều chỉnh YAML tự động.
  - Huấn luyện lại mô hình (Forecast / Regime).
- Hỗ trợ biểu đồ thống kê hiệu suất (Matplotlib).

---

## 💡 Luồng xử lý tín hiệu

1. EA gửi dữ liệu M15 + H1 → Server.
2. Server tính toán:
   - Regime (xu hướng thị trường)
   - Context Strength & Confidence
   - Forecast & LGB probabilities
3. Server trả về tín hiệu JSON:
   ```
   {
     "signal": "BUY",
     "entry_zone": 2400.5,
     "sl": 2388.0,
     "tp": 2436.0,
     "context": "BULL",
     "regime": "BULL_STRONG",
     "context_confidence": 0.92
   }
   ```
4. EA kiểm tra:
   - Nếu `context_confidence >= min_context` → kích hoạt lệnh.
   - Nếu ngược trend H1 → cảnh báo và bỏ qua.
   - Nếu giá chạm EntryZone → vào lệnh Limit tự động.
5. Auto Feedback phân tích log sau mỗi phiên để tinh chỉnh YAML.

---

## 🧩 Các Module Hỗ Trợ

| Module | Chức năng |
|---------|------------|
| `realtime_socket.py` | Nhận dữ liệu tick realtime từ MT5 hoặc Binance |
| `forecast_head.py` | Mô hình Transformer dự đoán hướng nến kế tiếp |
| `regime_label_encoder.pkl` | Bộ mã hóa label 6-class regime |
| `regime_scaler.pkl` | Chuẩn hóa feature đầu vào RegimeTransformer |
| `natron_multi_regime_h1.pt` | Trọng số mô hình Regime Transformer |
| `auto_feedback_engine.py` | Phân tích log và cập nhật YAML tự động |
| `natron_server_v5.py` | Server chính điều phối tất cả mô-đun |

---

## 🚀 Triển khai & Chạy

### 1️⃣ Khởi chạy Server
```bash
python3 natron_server_v5.py
```

### 2️⃣ Mở MT5 EA (Natron_EA)
- Cấu hình:
  - `ServerURL` → địa chỉ server local (vd: http://127.0.0.1:8000/predict)
  - `TF = M15`
- EA sẽ tự động gửi JSON → nhận tín hiệu → hiển thị dashboard realtime.

### 3️⃣ Chạy Feedback Learning (tùy chọn)
```bash
python3 auto_feedback_engine.py
```
Tự động phân tích log và tinh chỉnh YAML.

---

## 🧠 Logic chiến lược

| Tầng | Mục tiêu | Công nghệ |
|------|-----------|-----------|
| **Forecast Head** | Dự báo hướng nến tương lai | Transformer |
| **Regime Classifier** | Nhận dạng chu kỳ thị trường | Transformer (6 lớp) |
| **LGB Classifier** | Dự đoán xác suất Buy/Sell | LightGBM |
| **Confidence Calibration** | Chuẩn hóa xác suất | Temperature Scaling |
| **Context Filter** | Lọc tín hiệu yếu | Dynamic Thresholding |
| **Feedback Engine** | Học & tối ưu YAML tự động | Pandas + Numpy |
| **Execution Layer** | Theo dõi entry realtime | MQL5 socket |

---

## 📊 Biểu đồ & Đầu ra

| Tệp | Mô tả |
|------|-------|
| `logs/natron_predictions.csv` | Toàn bộ tín hiệu giao dịch & thống kê |
| `logs/regime_distribution.png` | Phân bố số lượng tín hiệu theo regime |
| `logs/winrate_vs_context.png` | So sánh winrate với context strength |
| `configs/Natron_EntryStable_Config_auto.yaml` | YAML tự động tinh chỉnh |

---

## 🛠 Hướng phát triển (2025–2026)

### 🚀 Lộ trình G1 → G13

| Giai đoạn | Mục tiêu | Thành phần chính | Mô tả ngắn |
|------------|-----------|------------------|-------------|
| **G1 – Multi-Regime Labeling** | Sinh nhãn huấn luyện cho 6 chế độ thị trường | Data labeling engine | Tự động gán nhãn `BULL_STRONG`, `BULL_WEAK`, `BEAR_STRONG`, `BEAR_WEAK`, `RANGE`, `VOLATILE` từ dữ liệu lịch sử. |
| **G2 – Context Strength Scoring** | Tính độ mạnh bối cảnh (context strength) | Probabilistic scoring | Đo chênh lệch xác suất giữa hướng tăng / giảm để định lượng xu hướng. |
| **G3 – Limit Entry & Cancel Logic** | Xây dựng vùng entry thông minh | Entry zone logic | Vào lệnh limit khi giá hồi về vùng hợp lý; tự hủy lệnh khi lệch xa hoặc hết thời gian. |
| **G4 – Realtime Execution Layer** | Phản ứng realtime với giá thị trường | Socket / API / MT5 bridge | Theo dõi tick realtime, xử lý entry, trailing stop, hủy lệnh tự động. |
| **G5 – Backtest & Live Demo** | Đánh giá và demo thực tế | Backtest engine + visualization | Kiểm tra độ chính xác & hiệu suất của bot trên dữ liệu lịch sử. |
| **G6 – Log Analyzer & Feedback Data** | Phân tích log chi tiết | Log parser + Pandas engine | Ghi toàn bộ tín hiệu để dùng cho học lại (feedback learning). |
| **G7 – Adaptive Feedback Learning** | Tự điều chỉnh YAML cấu hình | Auto optimizer | Tự học `min_context`, `entry_factor`, `SL/TP` và `risk` từ log giao dịch thực. |
| **G8 – Realtime Regime Monitor** | Giám sát biến động và regime realtime | Visualization dashboard | Hiển thị phân phối `context`, `signal`, `regime` theo thời gian. |
| **G9 – Forecast Head (Transformer)** | Thêm mô hình dự báo hướng nến kế tiếp | Transformer head | Kết hợp với LGB và Regime tạo vote tổng hợp. |
| **G10 – Reinforcement Fusion** | Tự học trọng số kết hợp mô hình | Reinforcement learner | Tự điều chỉnh trọng số giữa LGB / Forecast / Regime theo hiệu suất. |
| **G11 – Order Flow Estimator** | Ước lượng dòng tiền và imbalance | Volume analysis | Thêm proxy cảm nhận order flow từ wick, volume, imbalance. |
| **G12 – Sentiment Fusion Layer** | Tích hợp dữ liệu cảm xúc & tin tức | NLP sentiment engine | Phân tích tin tức và dòng tiền để tạo lớp ảnh hưởng cảm xúc. |
| **G13 – Strategy Selector & Stability Layer** | Chọn chiến lược theo trạng thái thị trường | Meta controller | Chọn chiến lược tối ưu, giám sát drawdown và đảm bảo ổn định hệ thống. |

---

🎯 **Mục tiêu cuối cùng:**  
Nâng cấp Natron lên **Quantan V1.0 – Galaxy-class AI Trading System**, gồm 3 tầng trí tuệ:
- **Forecast Layer:** Dự đoán xu hướng ngắn hạn (AI Transformer + LGB)
- **Regime Layer:** Hiểu chu kỳ thị trường (Regime Detection)
- **Execution Layer:** Thực thi & phản ứng realtime  
→ Một hệ thống **tự học – tự điều chỉnh – tự giao dịch** hoàn toàn độc lập.

---

## 👤 Tác giả
**vmh0104**  
Natron Project 2025 — AI Trading System for Professional Quant Automation.