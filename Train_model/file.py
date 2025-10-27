import os
import pandas as pd

def append_new_data(file_path: str, new_data):
    """
    Thêm dữ liệu mới vào file CSV hiện có. 
    Nếu file chưa tồn tại, sẽ tạo file mới và thêm tiêu đề.
    
    Args:
        file_path (str): Đường dẫn đến file CSV cần thêm dữ liệu.
        new_data (dict | pd.DataFrame): Dữ liệu mới cần thêm.
    """
    # Nếu dữ liệu truyền vào là dict thì chuyển thành DataFrame
    if isinstance(new_data, dict):
        new_data = pd.DataFrame([new_data])

    if not isinstance(new_data, pd.DataFrame):
        raise ValueError("new_data phải là dict hoặc pandas.DataFrame")

    # Kiểm tra file có tồn tại không
    file_exists = os.path.isfile(file_path)

    # Ghi dữ liệu, nếu file chưa tồn tại thì thêm header
    new_data.to_csv(file_path, mode='a', header=not file_exists, index=False)
    print(f"✅ Dữ liệu đã được thêm vào: {file_path}")

import numpy as np

def fix_missing_forecast_features(file_path: str, output_path: str = None):
    """
    Tự động tính và thêm 5 features còn thiếu trong file training_dataset_SMC.csv:
    ['trend_strength', 'volatility_index', 'momentum_bias', 'trend_adj', 'volatility_bin']

    Args:
        file_path (str): Đường dẫn đến file CSV gốc.
        output_path (str): Đường dẫn lưu file mới (nếu None, sẽ ghi đè file cũ).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    df = pd.read_csv(file_path)
    print(f"📊 Đọc file thành công: {df.shape[0]} dòng, {df.shape[1]} cột")

    # --- Tính 5 feature nếu chưa có ---
    if 'trend_strength' not in df.columns:
        df['trend_strength'] = (abs(df['EMA_20'] - df['EMA_50']) / df['EMA_200']).clip(0, 1)
    if 'volatility_index' not in df.columns:
        df['volatility_index'] = (df['ATR14'] * abs(df['RSI'] - 50) / 100).clip(0, None)
    if 'momentum_bias' not in df.columns:
        df['momentum_bias'] = ((df['EMA_20'] - df['EMA_50']) / df['EMA_50']).clip(-1, 1)
    if 'trend_adj' not in df.columns:
        if 'EMA20_slope' in df.columns and 'EMA50_slope' in df.columns:
            df['trend_adj'] = (df['EMA20_slope'] + df['EMA50_slope']) / 2
        else:
            df['trend_adj'] = 0
    if 'volatility_bin' not in df.columns:
        bins = pd.cut(df['ATR14'], bins=[0, 10, 25, np.inf], labels=[0, 1, 2])
        df['volatility_bin'] = bins.astype(int)

    # --- Xuất file mới ---
    output_path = output_path or file_path
    df.to_csv(output_path, index=False)
    print(f"✅ Đã bổ sung đầy đủ 5 features, lưu tại: {output_path}")


# --- Thực thi tự động khi chạy file ---
if __name__ == "__main__":
    # --- Đường dẫn file gốc ---
    file_path = "training_dataset_SMC.csv"

    # --- Kiểm tra và bổ sung 5 features còn thiếu ---
    print("🚀 Đang kiểm tra và bổ sung feature cho file huấn luyện...")
    try:
        fix_missing_forecast_features(file_path)
        print("🎯 Hoàn tất xử lý file training_dataset_SMC.csv — Sẵn sàng cho huấn luyện forecast model.")
    except Exception as e:
        print(f"❌ Lỗi khi xử lý file: {e}")