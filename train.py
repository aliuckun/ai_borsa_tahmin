import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import pickle
import random

# 🔹 Seed sabitle
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

class ProperLSTMModelStandard:
    def __init__(self, csv_path, window_size=30, test_size=0.2):
        self.csv_path = csv_path
        self.window_size = window_size
        self.test_size = test_size
        self.scaler = StandardScaler()
        self.model = None
        self.history = None

    def load_data(self):
        df = pd.read_csv(self.csv_path)
        df = df.drop('Date', axis=1)
        df = df.dropna()
        print(f"✓ Standartlaştırılmış veri yüklendi: {df.shape[0]} satır")
        return df

    def create_sequences(self, data):
        scaled = data.values
        X, y = [], []
        for i in range(self.window_size, len(scaled)):
            X.append(scaled[i - self.window_size:i])
            y.append(scaled[i, 0])  # Close fiyatı
        return np.array(X), np.array(y)

    def train_test_split_temporal(self, df):
        split_idx = int(len(df) * (1 - self.test_size))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        return train_df, test_df

    def build_model(self, feature_count):
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(self.window_size, feature_count)),
            Dropout(0.5),
            LSTM(64, return_sequences=True),
            Dropout(0.4),
            LSTM(32, return_sequences=False),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='mse',
            metrics=['mae']
        )
        self.model = model
        return model

    def get_callbacks(self, model_path):
        return [
            # ✅ Keras 3 için .weights.h5 uzantısı gerekli
            ModelCheckpoint(
                model_path, 
                monitor='val_loss', 
                save_best_only=True, 
                save_weights_only=True, 
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss', 
                patience=10,  # 🆕 10 epoch gelişme yoksa dur
                restore_best_weights=True, 
                verbose=1,
                min_delta=0.0001  # 🆕 En az 0.0001 iyileşme olmalı
            ),
            ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5,  # 🆕 Learning rate'i yarıya indir
                patience=5,  # 🆕 5 epoch sonra LR düşür
                min_lr=1e-7, 
                verbose=1
            )
        ]

    def train(self, X_train, y_train, X_test, y_test, model_path, model=None):
        if model is not None:
            self.model = model
        elif self.model is None:
            self.model = self.build_model(X_train.shape[2])

        callbacks = self.get_callbacks(model_path)
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=73,
            batch_size=16,
            callbacks=callbacks,
            verbose=1
        )
        self.history = history
        return history

    def evaluate(self, X_test, y_test, loaded_scaler):
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        y_test_inv = self._inverse_transform_standard(y_test, loaded_scaler)
        y_pred_inv = self._inverse_transform_standard(y_pred_scaled.flatten(), loaded_scaler)
        mae_original = np.mean(np.abs(y_test_inv - y_pred_inv))
        mape = np.mean(np.abs((y_test_inv - y_pred_inv) / y_test_inv)) * 100
        rmse = np.sqrt(np.mean((y_test_inv - y_pred_inv) ** 2))
        print(f"\n📊 Test Metrikleri:")
        print(f"   MAE: {mae_original:.3f}")
        print(f"   MAPE: {mape:.2f}%")
        print(f"   RMSE: {rmse:.3f}")
        return y_pred_inv, y_test_inv

    def _inverse_transform_standard(self, scaled_values, scaler):
        dummy = np.zeros((len(scaled_values), scaler.n_features_in_))
        dummy[:, 0] = scaled_values
        return scaler.inverse_transform(dummy)[:, 0]


# --- ANA BLOK ---
if __name__ == "__main__":
    symbols = ["AAPL", "NVDA", "MSFT", "AMZN", "INTC", "IBM", "KO", "GE", "WMT", "JNJ", "PG"]
    
    # ✅ Dosya uzantısını .weights.h5 olarak değiştirdik
    model_path = "C:/Users/ali/Desktop/ai_borsa_v1/models/multi_stock_bilstm_model.weights.h5"
    os.makedirs(os.path.dirname(model_path) or '.', exist_ok=True)

    for idx, symbol in enumerate(symbols, 1):
        print(f"\n{'='*60}")
        print(f"📈 [{idx}/{len(symbols)}] {symbol} İŞLENİYOR")
        print(f"{'='*60}")
        
        csv_path = f"C:/Users/ali/Desktop/ai_borsa_v1/data/interim/stdCsvFiles/{symbol}_std.csv"
        scaler_path = f"C:/Users/ali/Desktop/ai_borsa_v1/data/interim/skalers/{symbol}_scaler.pkl"

        # Dosya kontrolü
        if not os.path.exists(csv_path):
            print(f"⚠️  {csv_path} bulunamadı, atlanıyor...")
            continue
        if not os.path.exists(scaler_path):
            print(f"⚠️  {scaler_path} bulunamadı, atlanıyor...")
            continue

        # Pipeline oluştur
        pipeline = ProperLSTMModelStandard(csv_path, window_size=30, test_size=0.2)
        df = pipeline.load_data()

        # Veri hazırlama
        train_df, test_df = pipeline.train_test_split_temporal(df)
        X_train, y_train = pipeline.create_sequences(train_df)
        X_test, y_test = pipeline.create_sequences(test_df)

        print(f"✓ Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        # Model oluştur
        feature_count = X_train.shape[2]
        model = pipeline.build_model(feature_count)

        # Mevcut model varsa yükle
        if os.path.exists(model_path):
            try:
                print(f"📂 Mevcut model ağırlıkları yükleniyor: {model_path}")
                model.load_weights(model_path)
                print(f"✓ Ağırlıklar başarıyla yüklendi")
            except Exception as e:
                print(f"⚠️  Ağırlık yükleme hatası: {e}")
                print(f"🆕 Yeni model ağırlıkları kaydediliyor...")
                model.save_weights(model_path)
        else:
            print(f"🆕 İlk kez model oluşturuluyor ve kaydediliyor: {model_path}")
            model.save_weights(model_path)

        # Eğitim
        print(f"\n🚀 Model {symbol} için eğitiliyor...")
        pipeline.train(X_train, y_train, X_test, y_test, model_path, model=model)

        # Scaler yükle ve değerlendir
        try:
            with open(scaler_path, 'rb') as file:
                loaded_scaler = pickle.load(file)
            
            print(f"\n📊 Model {symbol} için değerlendiriliyor...")
            pipeline.evaluate(X_test, y_test, loaded_scaler)
        except Exception as e:
            print(f"⚠️  Değerlendirme hatası: {e}")

    print(f"\n{'='*60}")
    print(f"✅ TÜM SEMBOLLER İŞLENDİ")
    print(f"{'='*60}")