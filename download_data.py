# src/data/feature_engineering_pipeline_simple.py
import os
import logging
import pandas as pd
import yfinance as yf
import ta
from datetime import datetime, timedelta  # <-- eklendi

class FeatureEngineeringPipeline:
    """
    Ham veriyi indirir, teknik göstergeleri ekler ve CSV'ye kaydeder.
    Temizlik veya filtreleme yapılmaz.
    """

    def __init__(self, symbols, raw_path="data/raw", processed_path="data/raw", interval="4h", logger=None):
        self.symbols = symbols
        self.raw_path = raw_path
        self.processed_path = processed_path
        self.interval = interval
        os.makedirs(processed_path, exist_ok=True)

        if logger is None:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s"
            )
            self.logger = logging.getLogger(__name__)
        else:
            self.logger = logger

        # Basitleştirilmiş feature set
        self.selected_features = ['Close', 'Volume', 'SMA_20', 'RSI_14', 'MACD_diff']

    def download_daily_data(self, symbol, days_back=60):
        """
        Son 'days_back' kadar günün verisini indirir (varsayılan: 60 gün).
        """
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days_back)

        self.logger.info(f"{symbol} için {start_date} -> {end_date} aralığında günlük veri indiriliyor...")
        df = yf.download(symbol, start=start_date, end=end_date, interval="1d", progress=False)

        if df.empty:
            self.logger.warning(f"{symbol} için veri bulunamadı!")
            return None

        return df

    def resample_to_4h(self, df):
        if self.interval.endswith("h") and self.interval != "1d":
            hours = int(self.interval.replace("h", ""))
            df_4h = df.resample(f"{hours}H").ffill()
            return df_4h
        return df

    def add_technical_indicators(self, df):
        df = df.copy()
        close = df['Close'].squeeze()
        df['SMA_20'] = ta.trend.sma_indicator(close, window=20)
        df['RSI_14'] = ta.momentum.rsi(close, window=14)
        macd = ta.trend.MACD(close)
        df['MACD_diff'] = macd.macd_diff()
        return df

    def process_symbol(self, symbol):
        df = self.download_daily_data(symbol)
        if df is None:
            return None

        df_4h = self.resample_to_4h(df)
        df_features = self.add_technical_indicators(df_4h)

        # Güvenli kolon seçimi
        df_model = pd.DataFrame()
        for col in self.selected_features:
            if col in df_features.columns:
                df_model[col] = df_features[col].squeeze()

        # CSV kaydet
        filename = os.path.join(self.processed_path, f"{symbol}_{self.interval}_features.csv")
        df_model.to_csv(filename)
        self.logger.info(f"{symbol} özellikler kaydedildi: {filename}")

        # Son 5 veri satırı
        last_rows = df_model.tail(5)
        self.logger.info(f"{symbol} son 5 veri satırı:\n{last_rows}")

        return filename, last_rows

    def run_all(self):
        results = {}
        for symbol in self.symbols:
            self.logger.info(f"{symbol} işleniyor...")
            file_path, last_rows = self.process_symbol(symbol)
            if file_path:
                results[symbol] = {"file": file_path, "last_rows": last_rows}
        return results

if __name__ == "__main__":
    symbols = ["EBEBK.IS"]
    pipeline = FeatureEngineeringPipeline(symbols, interval="1d")

    results = pipeline.run_all()
    for symbol, data in results.items():
        print(f"{symbol} kaydedilen dosya: {data['file']}")
        print(f"{symbol} son 5 veri satırı:\n{data['last_rows']}\n")
