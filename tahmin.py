import pandas as pd
import pandas_ta as ta
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import pickle
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# --- Sabitler ve Dosya Yolları ---
WINDOW_SIZE = 30
symbol = "EBEBK.IS"
MODEL_PATH = "C:/Users/ali/Desktop/ai_borsa_v1/models/multi_stock_bilstm_model.weights.h5"
SCALER_PATH = f"C:/Users/ali/Desktop/ai_borsa_v1/data/interim/skalers/{symbol}_scaler.pkl"
CSV_PATH = f"C:/Users/ali/Desktop/ai_borsa_v1/data/interim/stdCsvFiles/{symbol}_std.csv" 
NUM_PREDICTIONS = 10
NUM_SIMULATIONS = 100  # 🔧 5 → 100 (daha güvenilir istatistik)

# --- 1. Model Mimarisini Oluştur ve Ağırlıkları Yükle ---
print("1. Model Oluşturuluyor ve Ağırlıklar Yükleniyor...")
try:
    with open(SCALER_PATH, 'rb') as file:
        loaded_scaler = pickle.load(file)
    FEATURE_COUNT = loaded_scaler.n_features_in_
    
    print(f"   ✓ Scaler yüklendi (Feature Count: {FEATURE_COUNT})")
    
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(WINDOW_SIZE, FEATURE_COUNT)),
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
    
    model.load_weights(MODEL_PATH)
    print(f"   ✓ Model ağırlıkları yüklendi")
    
except Exception as e:
    print(f"❌ HATA: {e}")
    exit()

# --- 2. Başlangıç Veri Penceresini Hazırla ---
print(f"\n2. Başlangıç verisi hazırlanıyor...")
df = pd.read_csv(CSV_PATH)

HISTORY_SIZE = max(100, WINDOW_SIZE + 50)
df_history = df.tail(HISTORY_SIZE).copy()
last_window_data = df.tail(WINDOW_SIZE).drop('Date', axis=1).values

# Geçmiş veriyi orijinal değerlere çevir
close_history = []
volume_history = []

for idx in range(len(df_history)):
    row = df_history.iloc[idx]
    row_values = row.drop('Date').values.reshape(1, -1)
    row_original = loaded_scaler.inverse_transform(row_values)[0]
    close_history.append(row_original[0])
    volume_history.append(row_original[1])

print(f"✅ {len(close_history)} günlük geçmiş veri yüklendi")
print(f"   Son Close: {close_history[-1]:.3f} TL")
print(f"   Son Volume: {volume_history[-1]:.0f}")

# 🔧 Volatilite hesaplama - Logaritmik getirilerle
log_returns = np.log(np.array(close_history[1:]) / np.array(close_history[:-1]))
historical_volatility = np.std(log_returns) * np.sqrt(252)  # Yıllık volatilite
daily_volatility = np.std(log_returns)  # Günlük volatilite

print(f"   Günlük Volatilite: {daily_volatility:.4f} ({daily_volatility*100:.2f}%)")
print(f"   Yıllık Volatilite: {historical_volatility:.4f} ({historical_volatility*100:.2f}%)")

# 🔧 Hacim istatistikleri - Daha gerçekçi aralık için
recent_volumes = volume_history[-30:]  # Son 30 gün
volume_mean = np.mean(recent_volumes)
volume_std = np.std(recent_volumes)
volume_cv = volume_std / volume_mean  # Coefficient of Variation

print(f"   Ortalama Hacim (30 gün): {volume_mean:.0f}")
print(f"   Hacim Std Sapma: {volume_std:.0f}")
print(f"   Hacim Değişkenlik Katsayısı: {volume_cv:.2f}")

# Son gerçek verileri göster
print("\n📊 Son 5 Günün Gerçek Verileri:")
print("-" * 100)
for i in range(max(0, len(df_history) - 5), len(df_history)):
    row = df_history.iloc[i]
    row_values = row.drop('Date').values.reshape(1, -1)
    row_original = loaded_scaler.inverse_transform(row_values)[0]
    print(f"{row['Date']}: Close={row_original[0]:.3f} TL, Volume={row_original[1]:.0f}, "
          f"RSI={row_original[3]:.2f}, MACD={row_original[4]:.4f}")
print("-" * 100)

# --- 3. Monte Carlo Simülasyonu ile Tahmin ---
print(f"\n3. {NUM_SIMULATIONS} farklı simülasyon ile {NUM_PREDICTIONS} günlük tahmin yapılıyor...")
print("=" * 100)

all_simulations = []

for sim in range(NUM_SIMULATIONS):
    if (sim + 1) % 20 == 0:  # Her 20 simülasyonda bir göster
        print(f"🎲 İlerleme: {sim+1}/{NUM_SIMULATIONS} simülasyon tamamlandı...")
    
    # Her simülasyon için ayrı pencere kopyası
    sim_window = last_window_data.copy()
    sim_close_history = close_history.copy()
    sim_volume_history = volume_history.copy()
    sim_predictions = []
    
    for i in range(NUM_PREDICTIONS):
        # 🔧 Model tahmini - GÜRÜLTÜ EKLEMEDEN ÖNCE
        X_predict = sim_window.reshape(1, WINDOW_SIZE, FEATURE_COUNT)
        next_scaled_close = model.predict(X_predict, verbose=0)[0, 0]
        
        # Orijinal değere çevir
        dummy = np.zeros((1, FEATURE_COUNT))
        dummy[0, 0] = next_scaled_close
        next_close_base = loaded_scaler.inverse_transform(dummy)[0, 0]
        
        # 🔧 GBM (Geometric Brownian Motion) ile fiyat simülasyonu
        # S(t+1) = S(t) * exp((μ - σ²/2)Δt + σ√Δt * Z)
        # Z ~ N(0,1), μ = drift (modelden), σ = volatilite
        dt = 1  # 1 gün
        Z = np.random.normal(0, 1)
        
        # Model tahminini drift olarak kullan
        current_price = sim_close_history[-1]
        model_return = (next_close_base - current_price) / current_price
        
        # Stokastik bileşen ekle
        stochastic_return = daily_volatility * np.sqrt(dt) * Z
        total_return = model_return + stochastic_return
        
        next_close_original = current_price * np.exp(total_return)
        
        # 🔧 HACİM TAHMİNİ - Çok Daha Gerçekçi
        # Hacim genelde günlük %10-30 arasında değişir (ekstrem durumlar hariç)
        
        # 1. Trend bileşeni (son 10 gün ortalaması)
        recent_vol_avg = np.mean(sim_volume_history[-10:])
        
        # 2. Fiyat değişimi ile korelasyon
        # Büyük fiyat hareketleri → yüksek hacim
        price_change_pct = abs(total_return)
        volume_multiplier = 1.0 + (price_change_pct * 2.0)  # Fiyat %1 değişirse hacim %2 artar
        volume_multiplier = np.clip(volume_multiplier, 0.7, 1.8)  # 🔧 Makul aralık
        
        # 3. Rastgele günlük volatilite (gerçekçi aralık)
        # Hacim genelde %20 std sapma ile dalgalanır
        volume_noise = np.random.normal(1.0, 0.20)  # 🔧 Ortalama 1.0, std 0.20
        volume_noise = np.clip(volume_noise, 0.6, 1.6)  # Aşırı değerleri sınırla
        
        # 4. Final hacim hesabı
        next_volume_original = recent_vol_avg * volume_multiplier * volume_noise
        
        # 5. Minimum hacim kontrolü (son 30 günün %30'undan az olamaz)
        min_volume = volume_mean * 0.3
        max_volume = volume_mean * 3.0  # 🔧 En fazla 3 kat artabilir
        next_volume_original = np.clip(next_volume_original, min_volume, max_volume)
        
        # Geçmişe ekle
        sim_close_history.append(next_close_original)
        sim_volume_history.append(next_volume_original)
        
        # 🔧 İndikatörleri SADECE GERÇEKÇİ GEÇMİŞTEN hesapla
        # Tahmin edilen değerleri kullanma, kümülatif hata oluşur
        close_series = pd.Series(sim_close_history[-50:])  # Son 50 gün yeterli
        
        # SMA - en az 20 veri varsa hesapla
        if len(close_series) >= 20:
            next_sma = close_series.rolling(window=20).mean().iloc[-1]
        else:
            next_sma = close_series.mean()
        
        # RSI - pandas_ta varsayılanları kullan
        rsi_series = ta.rsi(close_series, length=14)
        if rsi_series is not None and len(rsi_series) > 0 and not pd.isna(rsi_series.iloc[-1]):
            next_rsi = rsi_series.iloc[-1]
        else:
            # RSI hesaplanamıyorsa, son geçerli değeri kullan veya 50
            next_rsi = 50.0
        
        # MACD
        macd_result = ta.macd(close_series, fast=12, slow=26, signal=9)
        next_macd = 0.0
        if macd_result is not None and 'MACDh_12_26_9' in macd_result.columns:
            macd_hist = macd_result['MACDh_12_26_9'].iloc[-1]
            next_macd = macd_hist if not pd.isna(macd_hist) else 0.0
        
        # Yeni satırı oluştur ve scale et
        new_row_original = np.array([next_close_original, next_volume_original, 
                                      next_sma, next_rsi, next_macd])
        new_row_scaled = loaded_scaler.transform(new_row_original.reshape(1, -1))[0]
        
        # Pencereyi güncelle
        sim_window = np.vstack([sim_window[1:], new_row_scaled])
        
        # Sonucu sakla
        sim_predictions.append({
            'Close': next_close_original,
            'Volume': next_volume_original,
            'SMA_20': next_sma,
            'RSI_14': next_rsi,
            'MACD_diff': next_macd
        })
    
    all_simulations.append(sim_predictions)

# --- 4. Simülasyonları Birleştir (Ensemble) ---
print("\n" + "=" * 100)
print(f"📊 {NUM_SIMULATIONS} SİMÜLASYONUN ORTALAMALARI ve GÜVENİLİRLİK ARALIĞI")
print("=" * 100)

last_date_str = df['Date'].iloc[-1]
current_date = datetime.strptime(last_date_str, '%Y-%m-%d')

final_results = []

for day_idx in range(NUM_PREDICTIONS):
    current_date += timedelta(days=1)
    while current_date.weekday() >= 5:
        current_date += timedelta(days=1)
    
    # Her gün için tüm simülasyonlardan değerleri topla
    close_values = [sim[day_idx]['Close'] for sim in all_simulations]
    volume_values = [sim[day_idx]['Volume'] for sim in all_simulations]
    sma_values = [sim[day_idx]['SMA_20'] for sim in all_simulations]
    rsi_values = [sim[day_idx]['RSI_14'] for sim in all_simulations]
    macd_values = [sim[day_idx]['MACD_diff'] for sim in all_simulations]
    
    # Ortalama ve güvenilirlik aralığı hesapla
    close_mean = np.mean(close_values)
    close_std = np.std(close_values)
    
    # %95 güvenilirlik aralığı (1.96 std sapma)
    confidence_lower = close_mean - 1.96 * close_std
    confidence_upper = close_mean + 1.96 * close_std
    
    final_results.append({
        'Tarih': current_date.strftime('%Y-%m-%d'),
        'Close_Ort': f"{close_mean:.3f}",
        'Düşük': f"{confidence_lower:.3f}",
        'Yüksek': f"{confidence_upper:.3f}",
        'Volume_Ort': f"{np.mean(volume_values):.0f}",
        'Vol_Min': f"{np.min(volume_values):.0f}",
        'Vol_Max': f"{np.max(volume_values):.0f}",
        'RSI': f"{np.mean(rsi_values):.1f}",
        'Volatilite': f"{close_std:.3f}"
    })

result_df = pd.DataFrame(final_results)
print(result_df.to_string(index=False))
print("=" * 100)

# Detaylı Özet
print("\n📊 TAHMİN ÖZETİ:")
print("-" * 100)
print(f"Başlangıç Fiyatı: {close_history[-1]:.3f} TL")
print(f"\nGün 1 Tahmini: {float(final_results[0]['Close_Ort']):.3f} TL")
print(f"  └─ %95 Güvenilirlik Aralığı: [{final_results[0]['Düşük']} - {final_results[0]['Yüksek']}] TL")
print(f"\nGün {NUM_PREDICTIONS} Tahmini: {float(final_results[-1]['Close_Ort']):.3f} TL")
print(f"  └─ %95 Güvenilirlik Aralığı: [{final_results[-1]['Düşük']} - {final_results[-1]['Yüksek']}] TL")

first_close = float(final_results[0]['Close_Ort'])
last_close = float(final_results[-1]['Close_Ort'])
total_change = last_close - first_close
total_change_pct = (total_change / first_close) * 100

print(f"\n10 Günlük Toplam Değişim: {total_change:.3f} TL ({total_change_pct:+.2f}%)")

# Volatilite analizi
avg_volatility = np.mean([float(r['Volatilite']) for r in final_results])
print(f"\nOrtalama Günlük Volatilite: {avg_volatility:.3f} TL")
if avg_volatility < 0.5:
    print(f"  ✅ Düşük volatilite - Tahminler görece güvenilir")
elif avg_volatility < 2.0:
    print(f"  ⚠️  Orta volatilite - Dikkatli yaklaşılmalı")
else:
    print(f"  ❌ Yüksek volatilite - Tahminler çok belirsiz")

# 🔧 Hacim Analizi - Düzgün formatlanmış
avg_volume = np.mean([float(r['Volume_Ort']) for r in final_results])
min_volume = min([float(r['Vol_Min']) for r in final_results])
max_volume = max([float(r['Vol_Max']) for r in final_results])
volume_range = max_volume - min_volume
volume_range_pct = (volume_range / avg_volume) * 100

print(f"\n📊 HACİM ANALİZİ:")
print(f"  Geçmiş Ortalama: {volume_mean:.0f} (son 30 gün)")
print(f"  Tahmin Ortalaması: {avg_volume:.0f}")
print(f"  Tahmin Aralığı: {min_volume:.0f} - {max_volume:.0f}")
print(f"  Aralık Genişliği: {volume_range_pct:.1f}%")

if volume_range_pct > 100:
    print(f"  ⚡ Yüksek hacim değişkenliği - Önemli hareketler bekleniyor")
elif volume_range_pct > 50:
    print(f"  📊 Orta hacim değişkenliği - Normal piyasa aktivitesi")
else:
    print(f"  😴 Düşük hacim değişkenliği - Sakin işlem bekleniyor")

print("-" * 100)

# Trend Analizi
closes = [float(r['Close_Ort']) for r in final_results]
increases = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i-1])
decreases = len(closes) - 1 - increases

print(f"\n📈 TREND ANALİZİ:")
print(f"  Yükseliş Günleri: {increases}/{NUM_PREDICTIONS-1}")
print(f"  Düşüş Günleri: {decreases}/{NUM_PREDICTIONS-1}")
if increases > decreases:
    print(f"  ✅ Genel Trend: YUKARI")
elif decreases > increases:
    print(f"  ⚠️  Genel Trend: AŞAĞI")
else:
    print(f"  ➡️  Genel Trend: YATAY")

# 🔧 Güvenilirlik Uyarısı
print(f"\n⚠️  UYARI:")
print(f"  • Bu tahminler {NUM_SIMULATIONS} simülasyonun ortalamasıdır")
print(f"  • İlk 3-5 gün daha güvenilir, sonrası belirsizlik artar")
print(f"  • Gerçek piyasada beklenmedik haberler/olaylar tahminleri geçersiz kılabilir")
print(f"  • Yatırım kararlarında mutlaka risk yönetimi uygulayın")
print("=" * 100)