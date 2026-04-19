"""
PROJE: IMDb Sentiment Analysis - CNN + Attention Model Modülü

BU SAYFADA NELER YAPILDI?
1. Veri Yükleme: IMDb veri seti pandas ile projeye dahil edildi.
2. Ön İşleme: Yorum metinleri temizlenerek anlamlı kelimelere indirgenir.
3. Etiketleme: 'positive/negative' değerleri 1 ve 0 olarak sayısallaştırılır.
4. Vektörizasyon: Metinler tokenization ve padding ile sabit boyutlu sayısal verilere dönüştürülür.
5. Veri Bölme: Eğitim ve test veri setleri oluşturulur (train-test split).
6. Model Tasarımı: CNN + Attention tabanlı derin öğrenme modeli oluşturulur.
7. Model Eğitimi: Oluşturulan model veri ile eğitilir ve performansı gözlemlenir.

KULLANILAN TEKNOLOJİLER:
- Pandas (Veri okuma ve işleme)
- Custom Data Loader (Ön işleme ve vektörleştirme)
- Scikit-Learn (Train-test split)
- TensorFlow & Keras (Deep Learning modeli)
"""

# 1. Import Libraries (Kütüphanelerin İçe Aktarılması)
import pandas as pd
import data_loader as dl
from keras.layers import Input, Embedding, Conv1D, MaxPooling1D, GlobalMaxPooling1D, Dense, Dropout, Attention
from keras.models import Model
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pickle #Eğitilen modeli kaydetmek için


# 2. Load Dataset (Veri Setinin Yüklenmesi)
df = pd.read_csv("../data/IMDB Dataset.csv")

# 3. Preprocessing (Metin Ön İşleme)
df['review'] = df['review'].apply(dl.Standardize_Review_Text)

# 4. Label Encoding (Etiketleri Sayısallaştırma)
df = dl.Binary_Mapping_Sentiments(df)
y = df['sentiment'].values

# 5. Vectorization (Metinleri Sayısallaştırma)
X, tokenizer = dl.Vectorize_Data(df)

# 6. Train-Test Split (Veriyi Eğitim ve Test Olarak Ayırma)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7. Model Architecture (Model Mimarisi)
def Enhanced_CNN_Attention_Model(input_len=200, vocab_size=10000, embedding_dim=128):
    """
    Bu fonksiyon CNN + Attention tabanlı bir derin öğrenme modeli oluşturur:
        1. Embedding: Kelimeleri vektör uzayına taşır
        2. Conv1D Katmanları: Metindeki n-gram yapılarını öğrenir
        3. MaxPooling: Özellikleri özetler ve boyutu küçültür
        4. Attention: En önemli özelliklere odaklanır
        5. GlobalPooling: Tüm veriyi tek vektöre indirger
        6. Dense Katmanlar: Sınıflandırma işlemini gerçekleştirir
    """

    # Input katmanı
    inputs = Input(shape=(input_len,))

    # Embedding katmanı
    embedding_layer = Embedding(input_dim=vocab_size, output_dim=embedding_dim)(inputs)

    # 7.1. CNN Katmanları
    # A. Temel Özelliklerin Öğrenilmesi
    cnn1 = Conv1D(filters=32, kernel_size=5, activation="relu", padding="same")(embedding_layer)
    pool1 = MaxPooling1D(pool_size=2)(cnn1)
    drop1 = Dropout(0.6)(pool1)

    # B. Orta Düzey Özelliklerin Öğrenilmesi
    cnn2 = Conv1D(filters=64, kernel_size=5, activation="relu", padding="same")(drop1)
    pool2 = MaxPooling1D(pool_size=2)(cnn2)
    drop2 = Dropout(0.6)(pool2)

    # C. Derin Özelliklerin Öğrenilmesi
    cnn3 = Conv1D(filters=128, kernel_size=5, activation="relu", padding="same")(drop2)

    # D. Attention katmanı
    attention = Attention()([cnn3, cnn3])

    # E. Özellikleri tek vektöre indirgeme
    pooled_output = GlobalMaxPooling1D()(attention)

    # F. Dense Katmanları
    dense = Dense(64, activation="relu")(pooled_output)
    drop_final = Dropout(0.5)(dense)
    outputs = Dense(1, activation="sigmoid")(drop_final)

    # Model oluşturma ve derleme
    cnn_model = Model(inputs=inputs, outputs=outputs)
    cnn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    return cnn_model

    #8. Verilerin görselleştirilmesi
def Plot_Training_History(history,model):
    """
    Modelin eğitim sürecindeki doğruluk (accuracy) ve hata (loss) metriklerini
    yan yana grafikler halinde görselleştirir. Ayrıca karmaşıklık matrisi ve
    yorum uzunluğu dağılımını gösterir.
    """

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    # 8.1. Training & Test Accuracy (Eğitim ve Test Doğruluğu)
    # A. Accuracy Graph (Doğruluk Grafiği)
    ax1.plot(history.history['accuracy'], 'b-', label='Training (Eğitim)')
    ax1.plot(history.history['val_accuracy'], 'r-', linewidth=2, label='Validation (Test)')
    ax1.set_title('Model Accuracy – Model Başarısı')
    ax1.set_xlabel('Epochs – Eğitim Turları')
    ax1.set_ylabel('Accuracy – Doğruluk Oranı')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7)

    # 8.2. Confusion Matrix (Karmaşıklık Matrisi)
    # A. Compute Predictions (Tahminleri Hesapla)
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int)

    # B. Plot Confusion Matrix (Karmaşıklık Matrisini Çiz)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=['Negative – Negatif', 'Positive – Pozitif'],
                yticklabels=['Negative – Negatif', 'Positive – Pozitif'])
    ax2.set_title('Confusion Matrix – Karmaşıklık Matrisi')
    ax2.set_ylabel('True Label – Gerçek Değer')
    ax2.set_xlabel('Predicted Label – Model Tahmini')

    # 8.3. Review Length Distribution (Yorum Uzunluğu Dağılımı)
    # A. Count Words (Kelime Sayılarını Hesapla)
    review_lengths = np.count_nonzero(X_train, axis=1)
    positive_lengths = review_lengths[y_train == 1]
    negative_lengths = review_lengths[y_train == 0]

    # B. Plot Histogram (Histogramı Çiz)
    ax3.hist(positive_lengths, bins=30, alpha=0.5, color='green', label='Positive Reviews – Pozitif Yorumlar')
    ax3.hist(negative_lengths, bins=30, alpha=0.5, color='red', label='Negative Reviews – Negatif Yorumlar')
    ax3.set_title('Review Length Distribution – Yorum Uzunluğu Dağılımı')
    ax3.set_xlabel('Word Count – Kelime Sayısı')
    ax3.set_ylabel('Number of Reviews – Yorum Sayısı')
    ax3.legend()

    plt.tight_layout()
    plt.show()




    # 9. Model Training (Modelin Eğitilmesi)
# 9.1. Modeli oluşturma
my_model = Enhanced_CNN_Attention_Model()
my_model.summary()


# 9.2. Callback Configuration (Eğitim Kontrol Mekanizmaları)
# Early Stopping: Modelin aşırı öğrenmesini (overfitting) engelleyen sistem.
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True   # Eğitim bitince en yüksek başarıyı aldığı ana geri döner.
)

# 9.3. Modeli eğitme
print("Training Started – Model Eğitimi Başlıyor!")
history = my_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# 9.3. Eğitim sonuçlarını görselleştirme
Plot_Training_History(history, my_model)

# 9.4. Eğitim modelini ve Tokenizer'ı kaydetme
# Modeli kaydetme
my_model.save("imdb_sentiment_model1.keras")

# Tokenizer'ı kaydetme
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("Model ve Tokenizer başarıyla kaydedildi! Artık canlı analize hazırız. 🚀")