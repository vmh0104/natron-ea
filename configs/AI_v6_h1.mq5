//+------------------------------------------------------------------+
//| SMC_AI_FeatureClient_M15.mq5 (Step4A)                            |
//+------------------------------------------------------------------+
#property strict
#include <Trade/Trade.mqh>
#include <Trade/PositionInfo.mqh>
#include <Trade/OrderInfo.mqh>
#include <Trade/AccountInfo.mqh>
#include <Trade/OrderInfo.mqh>
CTrade         trade;       // dùng để Buy, Sell, Modify, Close
CPositionInfo  m_position;  // lấy thông tin các lệnh đang mở
COrderInfo     m_order; 


input ENUM_TIMEFRAMES TF = PERIOD_M15;
input bool   DebugLog      = true;
datetime g_lastBarTime = 0;
int LotSize = 0.15;
input string ServerURL = "http://127.0.0.1:8010/predict";
// --- Realtime Entry Engine ---
bool   g_waiting_entry = false;
string g_wait_signal   = "NONE";
double g_wait_entry    = 0.0;
double g_wait_sl       = 0.0;
double g_wait_tp       = 0.0;
double g_wait_risk     = 0.0;
datetime g_entry_time  = 0;
int    g_cancel_after_min = 15;   // Hủy nếu sau 10 phút chưa khớp
int g_hATR = INVALID_HANDLE;
// --- Dashboard globals ---
string g_signal = "NONE";
string g_reason = "";
string g_regime = "";
string g_context = "";
double g_conf = 0.0;
double g_entry = 0.0;
double g_sl = 0.0;
double g_tp = 0.0;
double g_buy = 0.0;
double g_sell = 0.0;
string g_forecast_dir = "";
double g_forecast_vote = 0.0;
double g_risk = 0.0;

double g_forecast_up  = 0.0;
double g_forecast_down = 0.0;

double g_lgb_buy = 0.0;
double g_lgb_sell = 0.0;

double g_bull_p = 0.0;
double g_bear_p = 0.0;
double g_side_p = 0.0;

double g_buy_p    = 0.0;
double g_sell_p   = 0.0;


ulong    g_pending_ticket  = 0;      // ticket lệnh limit (nếu có)


// === Context & Regime Info ===
double g_context_confidence = 0.0;
double g_context_strength   = 0.0;

// 🧠 Sentiment tracking
double g_sentiment_score = 0.0;
string g_sentiment_regime = "UNKNOWN";



void OnNewBar();   // ✅ khai báo trước
int OnInit()
{
   // --- Bắt đầu Timer mỗi 60 giây ---
   EventSetTimer(1);
   g_hATR = iATR(_Symbol, TF, 14);
   
   
   Print("==========================================================================");

   // --- Tiền nạp dữ liệu nến (đảm bảo có đủ dữ liệu chỉ báo) ---
   MqlRates rates[];
   for(int tries = 0; tries < 10; tries++)
   {
      int bars = CopyRates(_Symbol, TF, 0, 500 + tries*100, rates);
      Sleep(500);
      
   }

   // --- Đặt mốc ban đầu cho nến đã đóng ---
   g_lastBarTime = iTime(_Symbol, TF, 1); // chỉ lưu, KHÔNG gọi OnNewBar()

   return(INIT_SUCCEEDED);
}

bool HasOpenOrPendingPosition(const string sym)
{
   // 1) Position đang khớp
   for (int i=0; i<PositionsTotal(); ++i)
   {
      string psym = PositionGetSymbol(i);
      if (psym == sym) return true;
   }

   // 2) Pending orders (TRADES pool)
   int total = OrdersTotal();
   for (int i=0; i<total; ++i)
   {
      ulong ticket = OrderGetTicket(i);
      if (ticket==0) continue;
      if (!OrderSelect(ticket)) continue;

      if (OrderGetString(ORDER_SYMBOL) != sym) continue;

      ENUM_ORDER_TYPE type = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      if (type==ORDER_TYPE_BUY_LIMIT || type==ORDER_TYPE_SELL_LIMIT ||
          type==ORDER_TYPE_BUY_STOP  || type==ORDER_TYPE_SELL_STOP)
      {
         return true;
      }
   }
   return false;
}


// Huỷ mọi LIMIT (BUY_LIMIT/SELL_LIMIT) cho symbol
bool CancelPendingLimit(const string sym)
{
   bool ok_all = true;
   int total = OrdersTotal();
   for (int i = total - 1; i >= 0; --i)
   {
      ulong ticket = OrderGetTicket(i);
      if (ticket == 0) continue;
      if (!OrderSelect(ticket)) continue;

      string osym = OrderGetString(ORDER_SYMBOL);
      if (osym != sym) continue;

      ENUM_ORDER_TYPE type = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
      if (type == ORDER_TYPE_BUY_LIMIT || type == ORDER_TYPE_SELL_LIMIT)
      {
         if (!trade.OrderDelete(ticket))
         {
            PrintFormat("❌ CancelPendingLimit failed | ticket=%I64u | err=%d",
                        ticket, GetLastError());
            ok_all = false;
         }
         else
         {
            PrintFormat("✅ CancelPendingLimit success | ticket=%I64u | %s", 
                        ticket, EnumToString(type));
         }
      }
   }
   return ok_all;
}


void OnTick()
{
    // --- 1️⃣ Kiểm tra nếu đang chờ entry ---
    if (g_waiting_entry && !TradingDisabled)
    {
        double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
        double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
        double cur_price = (g_wait_signal == "BUY") ? ask : bid;

        double distance = MathAbs(cur_price - g_wait_entry);

        // ✅ Nếu giá đã chạm entry zone
        if (distance <= SymbolInfoDouble(_Symbol, SYMBOL_POINT) * 300)  // cho phép sai 3 pip
        {
            bool ok = SendLimitFromServer(g_wait_signal, g_wait_entry, g_wait_sl, g_wait_tp, g_wait_risk);
            if (ok)
            {
                PrintFormat(" PRICE HIT ENTRY ZONE | Signal=%s | Price=%.2f | Entry=%.2f",
                            g_wait_signal, cur_price, g_wait_entry);
                g_waiting_entry = false; // Reset trạng thái
            }
        }
        else
        {
            // ❌ Nếu chờ quá lâu mà giá chưa quay lại → hủy
            if (TimeCurrent() - g_entry_time > g_cancel_after_min * 60)
            {
                g_waiting_entry = false;
                PrintFormat(" Cancel waiting (%d min timeout) — Price=%.2f too far from Entry=%.2f",
                            g_cancel_after_min, cur_price, g_wait_entry);
            }
        }
    }

    // --- 2️⃣ Nếu đã có lệnh mở → quản lý trailing stop ---
    ManageTrailingStopsATR();
    double curEquity = AccountInfoDouble(ACCOUNT_EQUITY);
      double equityLoss = StartEquity - curEquity;
   
      if(equityLoss >= MaxDailyLoss)
      {
          TradingDisabled = true;
          PrintFormat(" DỪNG GIAO DỊCH! Lỗ tổng = %.2f USD (vượt %.2f USD)", equityLoss, MaxDailyLoss);
          return; // Dừng luôn, không mở thêm lệnh mới
      }
   
      if(TradingDisabled)
      {
          Print(" EA đang bị khóa do lỗ tổng vượt giới hạn.");
          return;
      }
      
      // ⚠️ Kiểm tra nếu đã có lệnh đang chạy thì không tạo thêm
      if(HasOpenOrPendingPosition(_Symbol))
      {
          return; // Dừng, không vào thêm lệnh
      }
      
      
}

// helper nhỏ
double GetATRCurrent()
{
   if(g_hATR==INVALID_HANDLE) return 0.0;
   double b[1]; if(CopyBuffer(g_hATR,0,0,1,b)>0) return b[0];
   return 0.0;
}




void OnDeinit(const int reason)
{
    EventKillTimer();
    for (int i = 0; i < 7; i++)
        ObjectDelete(0, "NatronDashLine" + IntegerToString(i));
}
void OnTimer()
{
    datetime lastClosedBar = iTime(_Symbol, TF, 1);
    if (lastClosedBar != 0 && lastClosedBar != g_lastBarTime)
    {
        g_lastBarTime = lastClosedBar;
        OnNewBar();   // vẫn gọi khi có nến mới
    }

    ManageTrailingStopsATR();  // trailing stop realtime

    // ✅ Cập nhật Dashboard liên tục mỗi 1s
    DrawDashboardLines();  // vẽ lại toàn bộ label

    
}


string jsonGet(string json, string key)
{
   string pattern = "\"" + key + "\":";
   int start = StringFind(json, pattern);
   if(start == -1)
      return "";

   start += StringLen(pattern);

   // Bỏ qua khoảng trắng
   while(StringGetCharacter(json, start) == ' ' || StringGetCharacter(json, start) == '\"')
      start++;

   int end = start;
   while(end < StringLen(json) && StringGetCharacter(json, end) != ',' && StringGetCharacter(json, end) != '}' && StringGetCharacter(json, end) != '\"')
      end++;

   string value = StringSubstr(json, start, end - start);
   StringTrimLeft(value);
   StringTrimRight(value);
   return value;
}



void GetHourDowSafe(int &hour, int &dow){
   datetime t = iTime(_Symbol, TF, 1);
   if(t==0) t = TimeLocal();
   MqlDateTime dt; TimeToStruct(t, dt);
   hour = (int)dt.hour;
   dow  = (int)dt.day_of_week;
}

int GetRates(MqlRates &rates[], int count){
   ArraySetAsSeries(rates, true);
   return CopyRates(_Symbol, TF, 0, count, rates);
}

//+------------------------------------------------------------------+
//| Thu thập indicator + feature Natron V5                           |
//+------------------------------------------------------------------+
bool GetIndicators(
   ENUM_TIMEFRAMES tf,
   double &ema20, double &ema50, double &ema200,
   double &rsi14, double &atr14,
   double &macdMain, double &macdSignal, double &macdHist,
   double &adx, double &trend_strength, double &trend_slope_delta,
   double &ema20_slope, double &ema50_slope,
   double &body_pct, double &atr_norm, int &vol_regime
)
{
   bool ok = true;

   // --- EMA ---
   int h20 = iMA(_Symbol, tf, 20, 0, MODE_EMA, PRICE_CLOSE);
   int h50 = iMA(_Symbol, tf, 50, 0, MODE_EMA, PRICE_CLOSE);
   int h200 = iMA(_Symbol, tf, 200, 0, MODE_EMA, PRICE_CLOSE);

   double b20[2], b50[2], b200[1];
   CopyBuffer(h20, 0, 0, 2, b20);
   CopyBuffer(h50, 0, 0, 2, b50);
   CopyBuffer(h200, 0, 0, 1, b200);

   ema20 = b20[0];
   ema50 = b50[0];
   ema200 = b200[0];

   ema20_slope = b20[0] - b20[1];
   ema50_slope = b50[0] - b50[1];

   // --- RSI ---
   int hRSI = iRSI(_Symbol, tf, 14, PRICE_CLOSE);
   double rsiBuf[1];
   CopyBuffer(hRSI, 0, 0, 1, rsiBuf);
   rsi14 = rsiBuf[0];

   // --- ATR ---
   int hATR = iATR(_Symbol, tf, 14);
   double atrBuf[1];
   CopyBuffer(hATR, 0, 0, 1, atrBuf);
   atr14 = atrBuf[0];
   
   double close_price = iClose(_Symbol, _Period, 1);
   
   
   // ===== MACD(12,26,9) =====
   int hMACD = iMACD(_Symbol, tf, 12, 26, 9, PRICE_CLOSE);
   if(hMACD == INVALID_HANDLE)
   {
      Print("❌ MACD handle invalid (indicator chưa sẵn sàng)");
      macdMain = macdSignal = macdHist = 0;
   }
   else
   {
      double m0[3], m1[3], m2[3];
      int c0 = CopyBuffer(hMACD, 0, 1, 3, m0);   // lấy 3 giá trị gần nhất
      int c1 = CopyBuffer(hMACD, 1, 1, 3, m1);
      int c2 = CopyBuffer(hMACD, 2, 1, 3, m2);
   
      if(c0>0 && c1>0)
      {
         macdMain   = m0[0];
         macdSignal = m1[0];
         macdHist   = (c2>0 ? m2[0] : (macdMain - macdSignal));  // fallback
      }
      else
      {
         macdMain = macdSignal = macdHist = 0.0;
         Print(" MACD chưa đủ dữ liệu (CopyBuffer trả về 0)");
      }
   }

   // --- ADX ---
   int hADX = iADX(_Symbol, tf, 14);
   double adxBuf[1];
   CopyBuffer(hADX, 0, 0, 1, adxBuf);
   adx = adxBuf[0];

   // --- Trend Strength ---
   trend_strength = (ema50 != 0.0) ? (ema20 - ema50) / ema50 : 0.0;

   static double prev_strength = 0;
   trend_slope_delta = trend_strength - prev_strength;
   prev_strength = trend_strength;

   // --- Body_pct ---
   double open1 = iOpen(_Symbol, tf, 1);
   double close1 = iClose(_Symbol, tf, 1);
   double high1 = iHigh(_Symbol, tf, 1);
   double low1  = iLow(_Symbol, tf, 1);
   body_pct = (high1 - low1 != 0.0) ? MathAbs(close1 - open1) / (high1 - low1) : 0.0;

   // --- ATR_norm ---
   atr_norm = (close1 != 0.0) ? (atr14 / close1) : 0.0;

   // --- Volatility Regime ---
   vol_regime = (atr_norm > 0.0018) ? 1 : 0;

   return ok;
}


input int ProfilePeriod = 240;
input int MPBins        = 30;
input int EQ_Window     = 20;
input double EQ_Tolerance = 0.0005;

bool ComputeMarketProfile(double &poc, double &vah, double &val){
   MqlRates r[]; int n=GetRates(r,ProfilePeriod); if(n<20) return false;
   double hi=-DBL_MAX, lo=DBL_MAX;
   for(int i=0;i<n;i++){ if(r[i].high>hi) hi=r[i].high; if(r[i].low<lo) lo=r[i].low; }
   double rng=hi-lo; if(rng<=0) return false;
   int bins=MPBins; double binSize=rng/bins;
   double vol[]; ArrayResize(vol,bins); ArrayInitialize(vol,0.0);
   for(int i=0;i<n;i++){
      double mid=0.5*(r[i].high+r[i].low);
      int bin=(int)MathFloor((mid-lo)/binSize);
      if(bin<0) bin=0; if(bin>=bins) bin=bins-1;
      vol[bin]+= (double)r[i].tick_volume;
   }
   int pocBin=0; double vmax=-1,total=0.0;
   for(int b=0;b<bins;b++){ total+=vol[b]; if(vol[b]>vmax){ vmax=vol[b]; pocBin=b; } }
   if(total<=0) return false;
   double target=total*0.7;
   int L=pocBin,R=pocBin; double acc=vol[pocBin];
   while(acc<target && (L>0 || R<bins-1)){
      double lv=(L>0)?vol[L-1]:-1, rv=(R<bins-1)?vol[R+1]:-1;
      if(lv>=rv && lv>0){ L--; acc+=lv; }
      else if(rv>0){ R++; acc+=rv; }
      else break;
   }
   poc= lo + binSize*(pocBin+0.5);
   val= lo + binSize*(L);
   vah= lo + binSize*(R+1);
   return true;
}

void LiquidityOBFeatures(MqlRates &r[], int n, int eq_window, double tol,
                         int &near_EQH, int &near_EQL,
                         int &sweep_up, int &sweep_down,
                         double &ob_bull, double &ob_bear){
   near_EQH=near_EQL=sweep_up=sweep_down=0; ob_bull=ob_bear=0.0;
   if(n<eq_window+2) return;
   double hh=-DBL_MAX,ll=DBL_MAX;
   for(int i=1;i<=eq_window;i++){ if(r[i].high>hh) hh=r[i].high; if(r[i].low<ll) ll=r[i].low; }
   double c=r[1].close,h=r[1].high,l=r[1].low,o=r[1].open; // nến vừa đóng (shift=1)
   double t=c*tol;
   if(MathAbs(h-hh)<=t) near_EQH=1;
   if(MathAbs(l-ll)<=t) near_EQL=1;
   if(h>=hh && c<hh) sweep_up=1;
   if(l<=ll && c>ll) sweep_down=1;

   int hATR=iATR(_Symbol,TF,14);
   double a1[2]; double atr14=0.0; if(CopyBuffer(hATR,0,1,1,a1)>0) atr14=a1[0];
   double body=MathAbs(c-o);
   double boa = (atr14>0)?(body/atr14):0.0;
   if(c>o) ob_bull=boa;
   if(c<o) ob_bear=boa;
}

void ExtraFeatures(MqlRates &r[], int n, double &ema20_slope, double &ema50_slope,
                   double &body_pct, int &in_premium, int &in_discount, double &dist_to_mid){
   int h20=iMA(_Symbol,TF,20,0,MODE_EMA,PRICE_CLOSE);
   int h50=iMA(_Symbol,TF,50,0,MODE_EMA,PRICE_CLOSE);
   double b20[4],b50[4];
   int c1=CopyBuffer(h20,0,1,4,b20);
   int c2=CopyBuffer(h50,0,1,4,b50);
   double e20=b20[0], e20_prev=(c1>=4)?b20[3]:e20;
   double e50=b50[0], e50_prev=(c2>=4)?b50[3]:e50;
   ema20_slope = e20 - e20_prev;
   ema50_slope = e50 - e50_prev;

   double rng=r[1].high - r[1].low;
   body_pct = (rng>0)? (r[1].close - r[1].open)/rng : 0.0;

   int N=50; double hi=-DBL_MAX,lo=DBL_MAX;
   int use=MathMin(N,n);
   for(int i=1;i<=use;i++){ if(r[i].high>hi) hi=r[i].high; if(r[i].low<lo) lo=r[i].low; }
   double mid=0.5*(hi+lo);
   in_premium = (r[1].close>mid)?1:0;
   in_discount= (r[1].close<mid)?1:0;
   dist_to_mid = r[1].close - mid;
}



// =============== BUILD JSON ===============

string BuildJSON27()
{
   // ====== Lấy dữ liệu giá ======
   MqlRates rates[];
   int need = 500;
   int n = GetRates(rates, need);
   if(n < 500)
   {
      PrintFormat(" Chờ thêm dữ liệu... hiện có %d nến, cần >= 500", n);
      return "";
   }

   // ====== 2️⃣ Thời gian (giờ & thứ) ======
   int hour = 0, dow = 0;
   GetHourDowSafe(hour, dow);

   // ====== 3️⃣ Chỉ báo kỹ thuật H1 ======
   // Sử dụng EMA(50,100,200), RSI(21), ATR(14), ADX(14)
   int h50 = iMA(_Symbol, TF, 50, 0, MODE_EMA, PRICE_CLOSE);
   int h100 = iMA(_Symbol, TF, 100, 0, MODE_EMA, PRICE_CLOSE);
   int h200 = iMA(_Symbol, TF, 200, 0, MODE_EMA, PRICE_CLOSE);
   double b50[2], b100[2], b200[1];
   CopyBuffer(h50, 0, 0, 2, b50);
   CopyBuffer(h100, 0, 0, 2, b100);
   CopyBuffer(h200, 0, 0, 1, b200);
   double ema50 = b50[0];
   double ema100 = b100[0];
   double ema200 = b200[0];
   double ema50_slope = b50[0] - b50[1];
   double ema100_slope = b100[0] - b100[1];

   int hRSI = iRSI(_Symbol, TF, 21, PRICE_CLOSE);
   double rsiBuf[1];
   CopyBuffer(hRSI, 0, 0, 1, rsiBuf);
   double rsi21 = rsiBuf[0];

   int hATR = iATR(_Symbol, TF, 14);
   double atrBuf[1];
   CopyBuffer(hATR, 0, 0, 1, atrBuf);
   double atr14 = atrBuf[0];

   int hADX = iADX(_Symbol, TF, 14);
   double adxBuf[2];
   CopyBuffer(hADX, 0, 0, 2, adxBuf);
   double adx = adxBuf[0];
   double prev_adx = adxBuf[1];
   double adx_delta = adx - prev_adx;

   double close1 = iClose(_Symbol, TF, 1);
   double open1 = iOpen(_Symbol, TF, 1);
   double high1 = iHigh(_Symbol, TF, 1);
   double low1 = iLow(_Symbol, TF, 1);
   double body_pct = (high1 - low1 != 0.0) ? MathAbs(close1 - open1) / (high1 - low1) : 0.0;
   double atr_norm = (close1 != 0.0) ? (atr14 / close1) : 0.0;
   int vol_regime = (atr_norm > 0.0018) ? 1 : 0;

   // ====== Trend Strength & Slope ======
   double trend_strength = (ema100 != 0.0) ? (ema50 - ema100) / ema100 : 0.0;
   static double prev_strength = 0;
   double trend_slope_delta = trend_strength - prev_strength;
   prev_strength = trend_strength;

   // ====== Premium/Discount & dist_to_mid ======
   // Dùng 50 nến gần nhất để lấy mid
   double hi=-DBL_MAX, lo=DBL_MAX;
   int N=50;
   int use=MathMin(N, n);
   for(int i=1;i<=use;i++){ if(rates[i].high>hi) hi=rates[i].high; if(rates[i].low<lo) lo=rates[i].low; }
   double mid=0.5*(hi+lo);
   int in_premium = (close1 > mid) ? 1 : 0;
   int in_discount = (close1 < mid) ? 1 : 0;
   double dist_to_mid = close1 - mid;

   // ====== Order Block strength & sweep features ======
   double ob_bull = 0.0, ob_bear = 0.0;
   int sweep_up = 0, sweep_down = 0;
   {
      double c = close1, h = high1, l = low1, o = open1;
      double hh=-DBL_MAX,ll=DBL_MAX;
      for(int i=1;i<=EQ_Window && i<n;i++){ if(rates[i].high>hh) hh=rates[i].high; if(rates[i].low<ll) ll=rates[i].low; }
      double t = c * EQ_Tolerance;
      if(h>=hh && c<hh) sweep_up=1;
      if(l<=ll && c>ll) sweep_down=1;
      double a1[2]; double atr14_=0.0; if(CopyBuffer(hATR,0,1,1,a1)>0) atr14_=a1[0];
      double body=MathAbs(c-o);
      double boa = (atr14_>0)?(body/atr14_):0.0;
      if(c>o) ob_bull=boa;
      if(c<o) ob_bear=boa;
   }

   // ====== Build JSON H1 ======
   string core = StringFormat(
      "{"
      "\"RSI_21\":%.8f,"
      "\"EMA_50\":%.8f,"
      "\"EMA_100\":%.8f,"
      "\"EMA_200\":%.8f,"
      "\"ADX\":%.8f,"
      "\"ATR14\":%.8f,"
      "\"ATR_norm\":%.10f,"
      "\"trend_strength\":%.10f,"
      "\"trend_slope_delta\":%.10f,"
      "\"adx_delta\":%.10f,"
      "\"Body_pct\":%.8f,"
      "\"EMA50_slope\":%.10f,"
      "\"EMA100_slope\":%.10f,"
      "\"in_premium\":%d,"
      "\"in_discount\":%d,"
      "\"dist_to_mid\":%.8f,"
      "\"OB_strength_bull\":%.8f,"
      "\"OB_strength_bear\":%.8f,"
      "\"sweep_up\":%d,"
      "\"sweep_down\":%d,"
      "\"hour\":%d,"
      "\"dow\":%d,"
      "\"vol_regime\":%d"
      "}",
      rsi21, ema50, ema100, ema200, adx, atr14, atr_norm,
      trend_strength, trend_slope_delta, adx_delta, body_pct,
      ema50_slope, ema100_slope,
      in_premium, in_discount, dist_to_mid,
      ob_bull, ob_bear, sweep_up, sweep_down,
      hour, dow, vol_regime
   );
   StringReplace(core, "\r", "");
   StringReplace(core, "\n", "");
   StringTrimLeft(core);
   StringTrimRight(core);
   return core;
}


 
string TrimAll(const string s){ string t=s; StringTrimLeft(t); StringTrimRight(t); return t; }

bool ExtractNumber(const string json, const string key, double &out)
{
   string pat = "\""+key+"\"";
   int k = StringFind(json, pat);
   if(k < 0) return false;

   int c = StringFind(json, ":", k);
   if(c < 0) return false;

   // đọc tới , hoặc }
   int i = c + 1;
   while(i < (int)StringLen(json) && (json[i]==' ' || json[i]=='\t' || json[i]=='\r' || json[i]=='\n')) i++;
   int j = i;
   while(j < (int)StringLen(json) && json[j]!=',' && json[j]!='}') j++;

   string raw = TrimAll(StringSubstr(json, i, j - i));
   out = StringToDouble(raw);
   return true;
}

bool ExtractString(const string json, const string key, string &out)
{
   string pat = "\""+key+"\"";
   int k = StringFind(json, pat);
   if(k < 0) return false;

   int c = StringFind(json, ":", k);
   if(c < 0) return false;

   int qs = StringFind(json, "\"", c+1);
   if(qs < 0) return false;
   int qe = StringFind(json, "\"", qs+1);
   if(qe < 0) return false;

   out = StringSubstr(json, qs+1, qe - qs - 1);
   return true;
} 
 
double GetNumber(const string text, const string key)
{
   int pos = StringFind(text, "\"" + key + "\"");
   if(pos < 0) return 0.0;

   int colon = StringFind(text, ":", pos);
   if(colon < 0) return 0.0;

   int comma = StringFind(text, ",", colon + 1);
   if(comma < 0) comma = StringFind(text, "}", colon + 1);
   if(comma < 0) return 0.0;

   string val = StringSubstr(text, colon + 1, comma - (colon + 1));
   StringTrimLeft(val);
   StringTrimRight(val);

   return StringToDouble(val);
}

//+------------------------------------------------------------------+
//| Hàm con: Lấy giá trị chuỗi từ JSON                               |
//+------------------------------------------------------------------+
string GetString(const string text, const string key)
{
   int pos = StringFind(text, "\"" + key + "\"");
   if(pos < 0) return "";

   int q1 = StringFind(text, "\"", pos + StringLen(key) + 2);
   int q2 = StringFind(text, "\"", q1 + 1);
   if(q1 < 0 || q2 < 0) return "";

   return StringSubstr(text, q1 + 1, q2 - (q1 + 1));
}

//+------------------------------------------------------------------+
//| Parse JSON phản hồi từ server Natron V5                          |
//+------------------------------------------------------------------+
bool ParseAIResponse(const string resp,
                     double &pbuy, double &psell,
                     string &sig,
                     double &entry_zone, double &sl, double &tp, double &risk)
{
   // --- 1️⃣ Kiểm tra dữ liệu phản hồi ---
   if (StringLen(resp) < 10)
   {
      Print("⚠️ ParseAIResponse: resp rỗng hoặc quá ngắn");
      return false;
   }

   // --- 2️⃣ Giải mã JSON ---
   pbuy       = GetNumber(resp, "BUY_proba");
   psell      = GetNumber(resp, "SELL_proba");
   entry_zone = GetNumber(resp, "entry_zone");
   sl         = GetNumber(resp, "sl");
   tp         = GetNumber(resp, "tp");
   risk       = GetNumber(resp, "risk");
   sig        = GetString(resp, "signal");

   // ✅ Thêm cập nhật các biến global (Regime, Context, Forecast) ngay tại đây
   string regime = GetString(resp, "regime");
   double ctx_conf = GetNumber(resp, "context_confidence");
   double ctx_strength = GetNumber(resp, "context_strength");
   string reason = GetString(resp, "reason");

   if (regime != "")        g_regime = regime;
   if (ctx_conf > 0)        g_context_confidence = ctx_conf;
   if (ctx_strength > 0)    g_context_strength = ctx_strength;
   if (reason != "")        g_reason = reason;

   // --- 3️⃣ Kiểm tra tín hiệu ---
   if (sig == "" || (pbuy == 0 && psell == 0))
   {
      Print("⚠️ ParseAIResponse: Không đủ dữ liệu hợp lệ từ server.");
      // ❗ vẫn update regime/context để dashboard không trống
      return false;
   }

   // --- 5️⃣ Cập nhật proba toàn cục ---
   g_lgb_buy  = pbuy;
   g_lgb_sell = psell;

   // --- 6️⃣ Nếu đã có lệnh chạy hoặc pending → bỏ qua ---
   if (HasOpenOrPendingPosition(_Symbol))
   {
      Print("⛔ Đã có lệnh đang chạy hoặc pending — bỏ qua tín hiệu mới.");
      return true; // ✅ không báo lỗi, chỉ bỏ qua tín hiệu
   }

   // --- 7️⃣ Nếu đang có lệnh limit chờ mà tín hiệu mới ngược chiều → hủy ---
   if (g_waiting_entry && sig != "" && sig != g_wait_signal)
   {
      PrintFormat("♻️ Tín hiệu mới ngược chiều (%s → %s) → hủy limit cũ", g_wait_signal, sig);
      CancelPendingLimit(_Symbol);
      g_waiting_entry = false;
   }

   // --- 8️⃣ Nếu có tín hiệu hợp lệ hoặc fallback đã sinh ---
   if (sig != "NONE" && entry_zone > 0 && sl > 0 && tp > 0)
   {
      g_wait_signal = sig;
      g_wait_entry  = entry_zone;
      g_wait_sl     = sl;
      g_wait_tp     = tp;
      g_wait_risk   = risk;
      g_entry_time  = TimeCurrent();
      g_waiting_entry = true;

      PrintFormat("⏳ Watch Entry → %s LIMIT @%.2f (SL=%.2f | TP=%.2f | Risk=%.2f%%)",
                  g_wait_signal, g_wait_entry, g_wait_sl, g_wait_tp, g_wait_risk);
      return true;
   }
   g_context_confidence = GetNumber(resp, "context_confidence");
   g_context_strength   = GetNumber(resp, "context_strength");
   g_reason             = GetString(resp, "reason");
   g_sentiment_score = GetNumber(resp, "sentiment_score");
   g_sentiment_regime = GetString(resp, "sentiment_regime");
   
   
   // --- 9️⃣ Nếu đến đây mà vẫn không hợp lệ ---
   g_waiting_entry = false;
   return false;
}

// Ví dụ cách gọi đúng
void CallAIOnce()
{
   string json = BuildJSON27();               // nhớ BuildJSON27() trả về {"features":{...}}
   if(json==""){ Print(" BuildJSON failed"); return; }

   string resp;
   if(!PostJSON(ServerURL, json, resp, 7000))
   {
      Print(" Request failed, resp=", resp);
      return;
   }

   double pb, ps; string sig;
   
   double entry_zone = 0.0, sl = 0.0, tp = 0.0, risk = 0.0;
   if(!ParseAIResponse(resp, pb, ps, sig, entry_zone, sl, tp, risk))
   {
      Print(" Parse response failed, raw=", resp);
      return;
   }
   string context  = GetString(resp, "context");
   double ctx_conf = GetNumber(resp, "context_confidence");
   string regime   = GetString(resp, "regime");
   string reason   = GetString(resp, "reason");
   string forecast_dir = GetString(resp, "forecast.direction");
   double forecast_vote = GetNumber(resp, "forecast.vote");
   

   PrintFormat(" AI Server → SIG=%s | Reason=%s | BUY=%.3f | SELL=%.3f | Entry=%.2f | SL=%.2f | TP=%.2f | Risk=%.2f%% | Context=%s (%.2f) | Regime=%s | Forecast=%s (vote=%.3f)",
               sig, reason, pb, ps, entry_zone, sl, tp, risk,
               context, ctx_conf, regime, forecast_dir, forecast_vote);
   PrintFormat(" AI Server → Context=%s (%.2f) | Regime=%s | Forecast=%s (vote=%.3f)",
               context, ctx_conf, regime, forecast_dir, forecast_vote);
  // --- Cập nhật dữ liệu dashboard ---
   g_signal        = sig;
   g_reason        = GetString(resp, "reason");
   g_context       = GetString(resp, "context");
   g_conf          = GetNumber(resp, "context_confidence");
   g_regime        = GetString(resp, "regime");
   g_entry         = entry_zone;
   g_sl            = sl;
   g_tp            = tp;
   g_buy           = pb;
   g_sell          = ps;
   g_forecast_dir  = GetString(resp, "forecast.direction");
   g_forecast_vote = GetNumber(resp, "forecast.vote");

// --- Gọi dashboard render ---
DrawDashboardLines();

}

   
//+------------------------------------------------------------------+
//| 📡 Gửi JSON tới Natron Server và nhận phản hồi                  |
//+------------------------------------------------------------------+
bool PostJSON(const string url, string json, string &resp, const int timeout_ms = 7000)
{
   // --- Làm sạch JSON trước khi gửi ---
   StringReplace(json, "\r", "");
   StringReplace(json, "\n", "");
   StringTrimLeft(json);
   StringTrimRight(json);
   
   // --- Loại ký tự thừa cuối cùng (nếu có)
   while(StringLen(json) > 0)
   {
      int lastChar = StringGetCharacter(json, StringLen(json) - 1);
      if(lastChar == '\r' || lastChar == '\n' || lastChar == 0 || lastChar == ' ' || lastChar == '"')
         json = StringSubstr(json, 0, StringLen(json) - 1);
      else
         break;
   }

   // --- Header HTTP ---
   string headers = "Content-Type: application/json\r\n";

   // --- Encode JSON thành bytes ---
   uchar post[];
   StringToCharArray(json, post, 0, WHOLE_ARRAY, CP_UTF8);

   uchar result[];
   string result_headers = "";

   // --- Gửi request ---
   int code = WebRequest("POST", url, headers, timeout_ms, post, result, result_headers);

   if(code == -1)
   {
      PrintFormat(" WebRequest failed | Error=%d | URL=%s", GetLastError(), url);
      return false;
   }

   // --- Chuyển phản hồi thành chuỗi ---
   resp = CharArrayToString(result, 0, -1, CP_UTF8);

   // --- Lấy các giá trị chính ---
   double buy_p, sell_p, entry, sl, tp, risk;
   string sig, reason, context;
   double ctx_conf;
   
   ExtractNumber(resp, "BUY_proba", buy_p);
   ExtractNumber(resp, "SELL_proba", sell_p);
   ExtractNumber(resp, "entry_zone", entry);
   ExtractNumber(resp, "sl", sl);
   ExtractNumber(resp, "tp", tp);
   ExtractNumber(resp, "risk", risk);
   ExtractString(resp, "signal", sig);
   ExtractString(resp, "reason", reason);
   ExtractString(resp, "context", context);
   ExtractNumber(resp, "context_confidence", ctx_conf);
   
   // --- Lấy block context_probs ---
   string ctx_block = GetJsonSection(resp, "context_probs");
   double bull_p = 0.0, bear_p = 0.0, side_p = 0.0;
   if(StringLen(ctx_block) > 0)
   {
      bull_p = GetNumberInBlock(ctx_block, "bull");
      bear_p = GetNumberInBlock(ctx_block, "bear");
      side_p = GetNumberInBlock(ctx_block, "side");
   }
   else
   {
      Print(" Không tìm thấy block context_probs trong resp");
   }

   // --- 🔮 Lấy các trường forecast ---
   double forecast_up = 0.0, forecast_down = 0.0, forecast_vote = 0.0;
   string forecast_dir = "";
   ExtractNumber(resp, "forecast_p_up", forecast_up);
   ExtractNumber(resp, "forecast_p_down", forecast_down);
   ExtractNumber(resp, "forecast_vote", forecast_vote);
   ExtractString(resp, "forecast_direction", forecast_dir);

   // --- In log gọn gàng, tách dòng ---
   Print("==============  Natron Response ==============");
   PrintFormat( "Symbol: %s", _Symbol);
   PrintFormat( "Signal: %s | Reason: %s", sig, reason);
   PrintFormat( "Context → bull=%.3f | bear=%.3f | side=%.3f", bull_p, bear_p, side_p);
   PrintFormat( "Forecast → UP=%.3f | DOWN=%.3f | Dir=%s", forecast_up, forecast_down, forecast_dir);
   PrintFormat( "LGB Proba → BUY=%.3f | SELL=%.3f", buy_p, sell_p);
   PrintFormat( "Entry=%.2f | SL=%.2f | TP=%.2f", entry, sl, tp);
      // Cập nhật biến toàn cục cho Dashboard
   g_forecast_dir  = forecast_dir;
   g_forecast_up   = forecast_up;
   g_forecast_down = forecast_down;
   g_bull_p   = bull_p;
   g_bear_p   = bear_p;
   g_side_p   = side_p;
   g_lgb_buy  = buy_p;
   g_lgb_sell = sell_p;
   DrawDashboardLines();
   // --- Kết quả ---
   return (code == 200);
}
   
   

   
// --- Quản lý lệnh AI ---
//+------------------------------------------------------------------+
//|       Natron Trade Controller (Server-driven Limit)              |
//+------------------------------------------------------------------+

// === Giới hạn rủi ro toàn ngày ===
input double MaxDailyLoss = 200.0;

double StartEquity     = 0.0;
bool   TradingDisabled = false;


// --- Trạng thái kết nối server ---
bool g_server_ok = false;


int CountOpenOrders()
{
   int count = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      string sym = PositionGetSymbol(i);
      if(sym == _Symbol)
         count++;
   }
   return count;
}


//+------------------------------------------------------------------+
//| Đóng tất cả lệnh đang mở của symbol hiện tại                     |
//+------------------------------------------------------------------+
void CloseAllOrders()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      string sym = PositionGetSymbol(i);
      if(sym == _Symbol)
      {
         if(PositionSelect(sym))
         {
            ENUM_POSITION_TYPE type = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
            if(type == POSITION_TYPE_BUY)
               trade.PositionClose(sym);
            else if(type == POSITION_TYPE_SELL)
               trade.PositionClose(sym);
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Hủy toàn bộ lệnh pending (limit / stop) của symbol hiện tại      |
//+------------------------------------------------------------------+
void CancelPendingOrders()
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;

      if(OrderSelect(ticket))
      {
         string sym = OrderGetString(ORDER_SYMBOL);
         ENUM_ORDER_TYPE type = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);

         if(sym == _Symbol &&
            (type == ORDER_TYPE_BUY_LIMIT || type == ORDER_TYPE_SELL_LIMIT ||
             type == ORDER_TYPE_BUY_STOP  || type == ORDER_TYPE_SELL_STOP))
         {
            bool canceled = trade.OrderDelete(ticket);
            PrintFormat(" Cancel pending #%I64u [%s] → %s",
                        ticket, EnumToString(type), (canceled ? "OK" : "FAILED"));
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Kiểm tra giới hạn lỗ ngày                                        |
//+------------------------------------------------------------------+
bool CheckDailyLossLimit()
{
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   double loss_today = StartEquity - equity;

   if(loss_today >= MaxDailyLoss)
   {
      if(!TradingDisabled)
      {
         TradingDisabled = true;
         PrintFormat(" MaxDailyLoss reached: %.2f / %.2f → stop trading", loss_today, MaxDailyLoss);
         CloseAllOrders();
      }
      return true;
   }
   return false;
}

//+------------------------------------------------------------------+
//| 💼 Gửi lệnh LIMIT theo tín hiệu server                           |
//+------------------------------------------------------------------+
bool SendLimitFromServer(string direction, double entry, double sl, double tp, double risk)
{
   if(entry <= 0 || sl <= 0 || tp <= 0)
   {
      PrintFormat(" Dữ liệu LIMIT không hợp lệ | entry=%.2f | sl=%.2f | tp=%.2f", entry, sl, tp);
      return false;
   }

   double lot = 0.28;
   double price_now = (direction == "BUY")
                       ? SymbolInfoDouble(_Symbol, SYMBOL_BID)
                       : SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double equity     = AccountInfoDouble(ACCOUNT_EQUITY);
   double tick_val   = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double point      = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double minLot     = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot     = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double distance = MathAbs(entry - price_now);
   
   if(risk > 0 && sl != entry)
   {
      double risk_value = equity * (risk / 100.0);           // $ risk theo %
      double sl_distance = MathAbs(entry - sl);              // khoảng cách giá tuyệt đối

      if(sl_distance > 0 && tick_val > 0)
      {
         
         // Chuẩn hóa theo step và giới hạn an toàn
         lot = 0.28;
      }
   }

   bool ok = false;
   if(direction == "BUY")
   {
      ok = trade.BuyLimit(
         lot, NormalizeDouble(entry, _Digits), _Symbol,
         NormalizeDouble(sl, _Digits), NormalizeDouble(tp, _Digits),
         ORDER_TIME_GTC, 0, "Natron BUY Limit"
      );
   }
   else if(direction == "SELL")
   {
      ok = trade.SellLimit(
         lot, NormalizeDouble(entry, _Digits), _Symbol,
         NormalizeDouble(sl, _Digits), NormalizeDouble(tp, _Digits),
         ORDER_TIME_GTC, 0, "Natron SELL Limit"
      );
   }

   if (ok)
    {
        PrintFormat(" %s LIMIT sent | Lot=%.2f | Entry=%.2f | SL=%.2f | TP=%.2f | Risk=%.2f%% | PriceNow=%.2f |  Entry distance = %.2f pips" ,
                    direction, lot, entry, sl, tp, risk, price_now, distance / _Point);
         g_pending_ticket = trade.ResultOrder();  // lưu ticket lệnh chờ
         PrintFormat("🎫 Pending ticket = %I64u", g_pending_ticket);
    }
    else
    {
        PrintFormat(" %s LIMIT failed | Code=%d | PriceNow=%.2f |Entry distance = %.2f pips",
                    direction, GetLastError(), price_now, distance / _Point);
    }
   return ok;
}




//+------------------------------------------------------------------+
//| 📈 Quản lý Trailing Stop dựa theo ATR (M15)                     |
//+------------------------------------------------------------------+
void ManageTrailingStopsATR(double trail_trigger_atr=1, double trail_step_atr=0.5)
{
   // ATR theo TF đang chạy
   int hATR = iATR(_Symbol, TF, 14);
   double atrBuf[1];
   if(CopyBuffer(hATR, 0, 0, 1, atrBuf)<=0) return;
   double atr = atrBuf[0]; if(atr<=0) return;

   double trigger = trail_trigger_atr * atr;
   double step    = trail_step_atr    * atr;

   for(int i=PositionsTotal()-1;i>=0;i--)
   {
      string sym = PositionGetSymbol(i);
      if(sym!=_Symbol) continue;
      if(!PositionSelect(sym)) continue;

      ENUM_POSITION_TYPE type=(ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
      double entry = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl    = PositionGetDouble(POSITION_SL);
      double tp    = PositionGetDouble(POSITION_TP);
      double price = (type==POSITION_TYPE_BUY)
                     ? SymbolInfoDouble(sym, SYMBOL_BID)
                     : SymbolInfoDouble(sym, SYMBOL_ASK);

      if(type==POSITION_TYPE_BUY)
      {
         double profit_dist = price - entry;
         if(profit_dist >= trigger)
         {
            double new_sl = price - step;
            if(new_sl > sl + 5*_Point)  // tránh dời quá sát
            {
               bool ok = trade.PositionModify(sym, NormalizeDouble(new_sl,_Digits), tp);
               if(ok) PrintFormat(" Trail BUY → SL=%.2f", new_sl);
            }
         }
      }
      else if(type==POSITION_TYPE_SELL)
      {
         double profit_dist = entry - price;
         if(profit_dist >= trigger)
         {
            double new_sl = price + step;
            if(sl<=0 || new_sl < sl - 5*_Point)
            {
               bool ok = trade.PositionModify(sym, NormalizeDouble(new_sl,_Digits), tp);
               if(ok) PrintFormat(" Trail SELL → SL=%.2f", new_sl);
            }
         }
      }
   }
}



//+------------------------------------------------------------------+
//| Nhận dữ liệu từ server JSON và thực thi                          |
//+------------------------------------------------------------------+
void HandleNatronServerSignal(string signal, double entry_zone, double sl, double tp, double risk)
{
   if(CheckDailyLossLimit()) return;

   if(signal=="BUY" || signal=="SELL")
   {
      bool result = SendLimitFromServer(signal, entry_zone, sl, tp, risk);
      if(result)
         PrintFormat(" %s LIMIT order placed successfully!", signal);
   }
   else
   {
      PrintFormat(" No trade signal (%s)", signal);
   }
}


// Lấy substring { ... } của block "context_probs": { ... }
string GetJsonSection(const string json, const string section_key)
{
   int pos = StringFind(json, "\"" + section_key + "\"");
   if(pos < 0) return "";
   int open = StringFind(json, "{", pos);
   if(open < 0) return "";
   // tìm dấu } tương ứng đơn giản (khối này phẳng, không lồng thêm)
   int close = StringFind(json, "}", open+1);
   if(close < 0) return "";
   return StringSubstr(json, open, close - open + 1);
}

// Rút 1 số trong 1 JSON block phẳng: {"bear":0.25,"bull":0.64,"side":0.11}
double GetNumberInBlock(const string block, const string key)
{
   // chịu luôn cả trường hợp có \" trong block (từ server escape)
   string clean = block;
   StringReplace(clean, "\\\"", "\"");

   int k = StringFind(clean, "\"" + key + "\":");
   if(k < 0) return 0.0;

   int start = k + StringLen(key) + 3;
   // giá trị dạng số đến dấu , hoặc }
   int end = StringFind(clean, ",", start);
   if(end < 0) end = StringFind(clean, "}", start);
   if(end < 0) return 0.0;

   string val = StringSubstr(clean, start, end - start);
   StringTrimLeft(val); StringTrimRight(val);
   // xóa nháy nếu lỡ là chuỗi
   StringReplace(val, "\"", "");
   return StringToDouble(val);
}




//+------------------------------------------------------------------+
//| 🔧 StringTrim — loại bỏ khoảng trắng đầu và cuối chuỗi           |
//+------------------------------------------------------------------+
string StringTrim(string text)
{
    int len = StringLen(text);
    if (len == 0) return text;

    int start = 0;
    while (start < len && (StringGetCharacter(text, start) == ' ' || StringGetCharacter(text, start) == '\t'))
        start++;

    int end = len - 1;
    while (end >= 0 && (StringGetCharacter(text, end) == ' ' || StringGetCharacter(text, end) == '\t'))
        end--;

    if (end < start) return "";

    return StringSubstr(text, start, end - start + 1);
}

void OnNewBar()
{
    if (TradingDisabled)
    {
        Print("⚠️ Trading disabled do vượt giới hạn lỗ.");
        return;
    }

    // --- 1️⃣ Build JSON gửi lên server ---
    string json = BuildJSON27();
    if (json == "")
    {
        Print("❌ BuildJSON thất bại — thiếu dữ liệu hoặc lỗi chỉ báo.");
        return;
    }

    // --- 2️⃣ Gửi JSON lên server Natron AI ---
    string resp = "";
    bool server_ok = PostJSON(ServerURL, json, resp, 7000);

    if (!server_ok)
    {
        Print("❌ Không nhận được phản hồi từ server (PostJSON fail).");
        g_server_ok = false;
        return;
    }

    // --- 3️⃣ Giải mã phản hồi từ server ---
    double pb = 0, ps = 0, entry_zone = 0, sl = 0, tp = 0, risk = 0;
    string sig = "NONE";

    if (!ParseAIResponse(resp, pb, ps, sig, entry_zone, sl, tp, risk))
    {

        g_server_ok = false;
        return;
    }

    g_server_ok = true;

       // --- 🧠 Trích xuất thêm dữ liệu ngữ cảnh ---
       // --- 🧠 Trích xuất ngữ cảnh & độ tin cậy ---
        // --- 🧠 Trích xuất ngữ cảnh & độ tin cậy ---
   string context = GetString(resp, "context");
   double conf    = GetNumber(resp, "context_confidence");
   string regime  = GetString(resp, "regime");
   
   // 🧩 Làm sạch chuỗi
   context = StringTrim(context);
   regime  = StringTrim(regime);
   
   // 🛡️ Kiểm tra giá trị hợp lệ
   if (context == "" || context == "null")  context = "UNKNOWN";
   if (conf <= 0 || conf > 1)               conf = 0.0;
   
   // --- 🧠 Ưu tiên regime do server trả về ---
   if (regime == "" || regime == "UNDEFINED")
   {
       // ✳️ Fallback logic: tự xác định từ context
       string ctx_lower = StringToLower(context);
   
       if (ctx_lower == "bull")
           regime = (conf >= 0.75 ? "BULL_STRONG" : "BULL_WEAK");
       else if (ctx_lower == "bear")
           regime = (conf >= 0.75 ? "BEAR_STRONG" : "BEAR_WEAK");
       else if (ctx_lower == "side")
           regime = "RANGE";
       else if (ctx_lower == "volatile")
           regime = "VOLATILE";
       else
           regime = "UNKNOWN";
   }
   
   // --- ✅ Log kết quả rõ ràng ---
   PrintFormat("Context=%s (Conf=%.2f) → Regime=%s", context, conf, regime);

    // --- 4️⃣ Ghi log phản hồi từ server ---
    PrintFormat("AI Server → SIG=%s | BUY=%.3f | SELL=%.3f | Entry=%.2f | SL=%.2f | TP=%.2f | Risk=%.2f%% | Context=%s (%.2f) | Regime=%s",
                sig, pb, ps, entry_zone, sl, tp, risk, context, conf, regime);

    // --- 5️⃣ Cập nhật dashboard thông tin mới ---
    double equity = AccountInfoDouble(ACCOUNT_EQUITY);
    int hATR = iATR(_Symbol, TF, 14);
    double atrBuf[1]; double atr = 0.0;
    if (CopyBuffer(hATR, 0, 0, 1, atrBuf) > 0) atr = atrBuf[0];


    // --- 6️⃣ Cập nhật biến toàn cục để theo dõi realtime ---
       g_signal  = sig;
       g_context = context;
       g_regime  = regime;
       g_conf    = conf;
       g_entry   = entry_zone;
       g_sl      = sl;
       g_tp      = tp;
       g_risk    = risk;

    // --- 7️⃣ Nếu có tín hiệu giao dịch, bật chế độ theo dõi realtime ---
       if (sig == "BUY" || sig == "SELL")
      {
          // --- Kiểm tra nếu đã có lệnh mở hoặc pending ---
          int openCount = CountOpenOrders();
          bool hasPending = false;
      
             for (int i = OrdersTotal() - 1; i >= 0; i--)
            {
                ulong ticket = OrderGetTicket(i);
                if (ticket == 0) continue;
                if (!OrderSelect(ticket)) continue;
            
                string sym = OrderGetString(ORDER_SYMBOL);
                ENUM_ORDER_TYPE type = (ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE);
            
                if (sym == _Symbol &&
                    (type == ORDER_TYPE_BUY_LIMIT || type == ORDER_TYPE_SELL_LIMIT ||
                     type == ORDER_TYPE_BUY_STOP  || type == ORDER_TYPE_SELL_STOP))
                {
                    hasPending = true;
                    break;
                }
            }
      
          // --- Nếu đang có lệnh, bỏ qua ---
          if (openCount > 0 || hasPending)
          {
              PrintFormat("⛔ Already have open/pending order (%d/%s). Skip new signal %s.",
                          openCount, (hasPending ? "pending" : "none"), sig);
              return;
          }
      
          // --- Nếu không có lệnh nào → bật chế độ chờ realtime entry ---
          g_waiting_entry = true;
          g_wait_signal   = sig;
          g_wait_entry    = entry_zone;
          g_wait_sl       = sl;
          g_wait_tp       = tp;
          g_wait_risk     = risk;
          g_entry_time    = TimeCurrent();
      
          PrintFormat(" Realtime Watch → %s chờ vùng EntryZone %.2f (SL=%.2f | TP=%.2f | Risk=%.2f%%)",
                      sig, entry_zone, sl, tp, risk);
      }
    else
    {
        g_waiting_entry = false;
        Print("Không có tín hiệu giao dịch (signal=NONE).");
    }

    // --- 8️⃣ Kiểm tra giới hạn lỗ tổng ---
    if (CheckDailyLossLimit())
    {
        TradingDisabled = true;
        Print(" Dừng giao dịch do vượt giới hạn lỗ!");
    }
      DrawDashboardLines(); 
    Print("==========================================================================");
}



void DrawDashboardLines()
{
    string prefix = "NatronDash";
    int fontsize = 22;
    string font = "Consolas";
    color textColor = clrSilver;

    double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
    double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
    double equity = AccountInfoDouble(ACCOUNT_EQUITY);
    double atr = GetATRCurrent();

    // 🧹 Xóa label cũ
    int total = ObjectsTotal(0);
    for(int i=total-1; i>=0; i--)
    {
        string obj = ObjectName(0, i);
        if(StringSubstr(obj, 0, 9) == "NatronDash" || StringFind(obj, "Natron_BG") >= 0)
            ObjectDelete(0, obj);
    }

    // 📏 Lấy kích thước chart
    long chart_width = 0, chart_height = 0;
    ChartGetInteger(0, CHART_WIDTH_IN_PIXELS, 0, chart_width);
    ChartGetInteger(0, CHART_HEIGHT_IN_PIXELS, 0, chart_height);
    int center_x = (int)(chart_width / 2);

    // ⚙️ Dòng cơ bản
    string base_lines[];
    int idx = 0;
    ArrayResize(base_lines, 1); base_lines[idx++] = StringFormat("NATRON AI V6 — %s", _Symbol);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| Signal: %s |", g_signal);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| Regime: %s | ATR: %.2f |", g_regime, atr);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| Context Probs: Bull=%.3f | Bear=%.3f | Side=%.3f |", g_bull_p, g_bear_p, g_side_p);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| Forecast: %s %.2f ↑ | %.2f ↓ |", g_forecast_dir, g_forecast_up, g_forecast_down);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| LGB: BUY=%.3f | SELL=%.3f |", g_lgb_buy, g_lgb_sell);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| Equity: %.2f | SELL: %.2f | BUY: %.2f |", equity, bid, ask);
    ArrayResize(base_lines, idx+1); base_lines[idx++] = StringFormat("| Sentiment: %.2f | Regime Hint: %s |", g_sentiment_score, g_sentiment_regime);
    // === Vẽ chữ (căn giữa ngang, giữ Y cố định ở đầu chart)
    for (int i=0; i<ArraySize(base_lines); i++)
    {
        string name = prefix + IntegerToString(i);
        ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
        ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
        ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_CENTER);
        ObjectSetInteger(0, name, OBJPROP_XDISTANCE, center_x);
        ObjectSetInteger(0, name, OBJPROP_YDISTANCE, 20 + i*(fontsize + 6));
        ObjectSetInteger(0, name, OBJPROP_FONTSIZE, fontsize);
        ObjectSetString(0, name, OBJPROP_FONT, font);
        ObjectSetInteger(0, name, OBJPROP_COLOR, textColor);
        ObjectSetString(0, name, OBJPROP_TEXT, base_lines[i]);
        
           // 🎨 Đổi màu text theo Regime
       color regimeColor = clrSilver;
       if (StringFind(g_regime, "BULL") == 0)
           regimeColor = clrLime; // xanh lá
       else if (StringFind(g_regime, "BEAR") == 0)
           regimeColor = clrRed; // đỏ
       else if (StringFind(g_regime, "RANGE") == 0)
           regimeColor = clrGold; // vàng
       else if (StringFind(g_regime, "VOLATILE") == 0)
           regimeColor = clrOrangeRed; // cam
   
       ObjectSetInteger(0, name, OBJPROP_COLOR, regimeColor);
       ObjectSetString(0, name, OBJPROP_TEXT, base_lines[i]);
        
        
    }

    // 🕒 Time - tự động dính đáy chart, căn giữa
    string clock_name = prefix + "_Clock";
    ObjectCreate(0, clock_name, OBJ_LABEL, 0, 0, 0);
    ObjectSetInteger(0, clock_name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
    ObjectSetInteger(0, clock_name, OBJPROP_ANCHOR, ANCHOR_CENTER);
    ObjectSetInteger(0, clock_name, OBJPROP_FONTSIZE, fontsize);
    ObjectSetString(0, clock_name, OBJPROP_FONT, font);
    ObjectSetInteger(0, clock_name, OBJPROP_COLOR, clrSilver);
    ObjectSetInteger(0, clock_name, OBJPROP_XDISTANCE, center_x);

    int clock_y = (int)chart_height - 100;   // đẩy Time lên cao hơn 100px
    if (clock_y < 10) clock_y = 10;
    ObjectSetInteger(0, clock_name, OBJPROP_YDISTANCE, clock_y);
    ObjectSetString(0, clock_name, OBJPROP_TEXT, "Time: " + TimeToString(TimeLocal(), TIME_SECONDS));

    // ============================================================
    // 🕓 Hiển thị trạng thái đặc biệt (No Trade hoặc Waiting Entry)
    // ============================================================

    // ⚠️ Nếu không có lệnh hợp lệ (NONE hoặc yếu context)
    if (g_wait_signal == "" || g_wait_signal == "NONE")
    {
        string note_name = prefix + "_NoTrade";
        ObjectCreate(0, note_name, OBJ_LABEL, 0, 0, 0);
        ObjectSetInteger(0, note_name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
        ObjectSetInteger(0, note_name, OBJPROP_ANCHOR, ANCHOR_CENTER);
        ObjectSetInteger(0, note_name, OBJPROP_FONTSIZE, fontsize);
        ObjectSetString(0, note_name, OBJPROP_FONT, font);
        ObjectSetInteger(0, note_name, OBJPROP_COLOR, clrSilver);
        ObjectSetInteger(0, note_name, OBJPROP_XDISTANCE, center_x);
        ObjectSetInteger(0, note_name, OBJPROP_YDISTANCE, clock_y - (fontsize + 10));
        ObjectSetString(0, note_name, OBJPROP_TEXT,
               StringFormat("No Trade — %s (Ctx=%.2f)", (g_reason != "" ? g_reason : "waiting"), g_context_confidence));
    }

    // 🔄 Nếu đang chờ khớp limit (g_waiting_entry)
    if (g_waiting_entry)
    {
        string wait_name = prefix + "_Waiting";
        ObjectCreate(0, wait_name, OBJ_LABEL, 0, 0, 0);
        ObjectSetInteger(0, wait_name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
        ObjectSetInteger(0, wait_name, OBJPROP_ANCHOR, ANCHOR_CENTER);
        ObjectSetInteger(0, wait_name, OBJPROP_FONTSIZE, fontsize);
        ObjectSetString(0, wait_name, OBJPROP_FONT, font);
        ObjectSetInteger(0, wait_name, OBJPROP_COLOR, clrSilver);
        ObjectSetInteger(0, wait_name, OBJPROP_XDISTANCE, center_x);
        ObjectSetInteger(0, wait_name, OBJPROP_YDISTANCE, clock_y - (2*(fontsize + 10)));
        ObjectSetString(0, wait_name,OBJPROP_TEXT,
            StringFormat("Waiting Entry %s @ %.2f (SL=%.2f | TP=%.2f)",
                         g_wait_signal, g_wait_entry, g_wait_sl, g_wait_tp));
    }
    
   
    

}



//+------------------------------------------------------------------+
//| 🧩 G8 - Realtime Order Event Tracker (HTTP Mode for macOS)       |
//+------------------------------------------------------------------+

input string EventServerURL = "http://127.0.0.1:8010/event";  // API nhận log
datetime g_last_event_check = 0;
input int EventCheckInterval = 5; // giây

//--- ⚙️ Hàm gửi JSON payload lên server
bool SendEventToServer(string payload)
{
    // Chuyển chuỗi JSON thành mảng byte
    uchar data[];
    StringToCharArray(payload, data);

    char result[];
    string result_headers = "";
    string headers = "Content-Type: application/json\r\n";
    int timeout = 5000;

    // ✅ Gửi request HTTP POST
    bool ok = WebRequest("POST", EventServerURL, headers, timeout, data, result, result_headers);

    if (!ok)
    {
        int err = GetLastError();
        PrintFormat("❌ WebRequest failed (%d) → %s", err, EventServerURL);
        if (err == 4060)
            Print("⚠️ Cần bật: Tools → Options → Expert Advisors → Allow WebRequest for listed URL");
        return false;
    }

    string response = CharArrayToString(result);
    PrintFormat("✅ Event sent: %s", response);
    return true;
}

//--- ⚙️ Hàm kiểm tra trạng thái lệnh và gửi sự kiện realtime
void CheckOrderEvents()
{
    if (TimeCurrent() - g_last_event_check < EventCheckInterval)
        return;
    g_last_event_check = TimeCurrent();

    int total = OrdersTotal();
    if (total == 0) return;

    for (int i = total - 1; i >= 0; i--)
    {
        ulong ticket = OrderGetTicket(i);
        if (ticket == 0) continue;
        if (!OrderSelect(ticket)) continue;

        string sym = OrderGetString(ORDER_SYMBOL);
        ENUM_ORDER_STATE state = (ENUM_ORDER_STATE)OrderGetInteger(ORDER_STATE);

        double open_price = OrderGetDouble(ORDER_PRICE_OPEN);
        double sl = OrderGetDouble(ORDER_SL);
        double tp = OrderGetDouble(ORDER_TP);
        double profit = 0.0;

        if (state == ORDER_STATE_FILLED && PositionSelect(sym))
            profit = PositionGetDouble(POSITION_PROFIT);

        string status = "ACTIVE";
        if (state == ORDER_STATE_FILLED) status = "FILLED";
        else if (state == ORDER_STATE_CANCELED) status = "CANCELED";
        else if (state == ORDER_STATE_EXPIRED) status = "EXPIRED";
        else if (state == ORDER_STATE_PARTIAL) status = "PARTIAL";

        double rr = 0.0;
        if (tp > sl && open_price != 0)
            rr = MathAbs(tp - open_price) / MathAbs(open_price - sl);

        string payload = StringFormat(
            "{\"timestamp\":\"%s\",\"symbol\":\"%s\",\"ticket\":%d,"
            "\"entry\":%.2f,\"sl\":%.2f,\"tp\":%.2f,\"profit\":%.2f,"
            "\"status\":\"%s\",\"rr\":%.2f,\"risk\":%.2f,"
            "\"context\":\"%s\",\"regime\":\"%s\"}",
            TimeToString(TimeCurrent(), TIME_DATE | TIME_SECONDS),
            sym, (int)ticket, open_price, sl, tp, profit,
            status, rr, g_risk, g_context, g_regime
        );

        SendEventToServer(payload);
    }
}


