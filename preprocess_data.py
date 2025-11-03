import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

symbols = ["AAPL", "NVDA", "MSFT", "AMZN", "INTC", "IBM", "KO", "GE", "WMT", "JNJ", "PG"]
symbols = ["EBEBK.IS"]
for symbol in symbols:
    raw_path = f"C:/Users/ali/Desktop/ai_borsa_v1/data/raw/{symbol}_1d_features.csv"
    scaler_filename = f"C:/Users/ali/Desktop/ai_borsa_v1/data/interim/skalers/{symbol}_scaler.pkl"
    output_filename = f"C:/Users/ali/Desktop/ai_borsa_v1/data/interim/stdCsvFiles/{symbol}_std.csv"

    # Gerekli klasörleri oluştur (varsa hiçbir şey yapmaz)
    os.makedirs(os.path.dirname(scaler_filename), exist_ok=True)
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)

    if not os.path.exists(raw_path):
        print(f"CSV bulunamadı: {raw_path} — atlanıyor.")
        continue

    df = pd.read_csv(raw_path)

    numerical_cols = ['Close', 'Volume', 'SMA_20', 'RSI_14', 'MACD_diff']
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numerical_cols])

    # Scaler'ı kaydet
    with open(scaler_filename, 'wb') as file:
        pickle.dump(scaler, file)

    df_scaled = pd.DataFrame(scaled_data, columns=numerical_cols)
    df_scaled.insert(0, 'Date', df['Date'])
    df_scaled.to_csv(output_filename, index=False)

    print(f"{symbol}: scaler kaydedildi -> {scaler_filename}")
    print(f"{symbol}: standartlaştırılmış CSV -> {output_filename}")
    print("-" * 40)
