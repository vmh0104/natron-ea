import requests, json

data = {
    "time": "2025-10-27T10:00:00Z",
    "open": 98000.0,
    "high": 98250.0,
    "low": 97800.0,
    "close": 98150.0,
    "tick_volume": 2400,

    "RSI_21": 58.2,
    "EMA_50": 98080.0,
    "EMA_100": 97750.0,
    "EMA_200": 96000.0,
    "ADX": 32.5,
    "ATR14": 420.0,
    "ATR_norm": 0.0043,

    "trend_strength": 0.64,
    "trend_slope_delta": 0.18,
    "adx_delta": 0.07,
    "Body_pct": 0.63,
    "EMA50_slope": 120.0,
    "EMA100_slope": 90.0,

    "in_premium": 1,
    "in_discount": 0,
    "dist_to_mid": 150.0,

    "OB_strength_bull": 1.4,
    "OB_strength_bear": 0.2,
    "sweep_up": 0,
    "sweep_down": 0,

    "hour": 10,
    "dow": 1,

    "vol_regime": 1
  }
resp = requests.post("http://127.0.0.1:8020/predict", json=data)
print(json.dumps(resp.json(), indent=2))