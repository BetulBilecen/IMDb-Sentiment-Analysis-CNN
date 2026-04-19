"""
PROJE: IMDb Sentiment Analysis - Veri Ön İşleme (Preprocessing) Modülü

BU SAYFADA NELER YAPILDI?
1. Veri Temizleme: BeautifulSoup (HTML), Regex (Gürültü) ve NLTK (Stopwords) ile
   metinler sadece anlamlı kelimelere indirgenir.
2. Vektörizasyon: Kelimeler sayısal ID'lere dönüştürülerek sabit uzunlukta
   dizilere (Padding) çevrilir.
3. Etiketleme: 'positive' ve 'negative' ifadeleri modelin anlayacağı
   1 ve 0 değerlerine dönüştürülür.

KULLANILAN TEKNOLOJİLER:
- Pandas (Veri okuma ve işleme)
- BeautifulSoup & Regex (Metin temizleme)
- NLTK (Stopwords kaldırma)
- TensorFlow & Keras (Tokenization ve Padding)
"""


    # 1. Import Libraries (Kütüphanelerin İçe Aktarılması)
import pandas as pd
import re
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

    # 2. Load Dataset (Veri Setinin Yüklenmesi)

# Stopwords veri setinin indirilmesi
nltk.download('stopwords')

# İngilizce etkisiz kelimeler (stopwords) set haline getirildi
STOP_WORDS = set(stopwords.words('english'))

    # 3. Dataset Information Function (Veri Seti Bilgi Fonksiyonu)
def Info_Imbd_Data(_df):
    """
    Bu fonksiyon veri seti hakkında genel bilgileri verir:
        - Sütun isimleri
        - Toplam veri sayısı
        - Eksik (null) değerler
        - Duygu dağılımı (sentiment distribution)
    """
    # Sütun isimlerini yazdırma
    print("\n --- General Information About The Dataset ---")
    print(f"Columns: { _df.columns.tolist()}")

    # Toplam veri sayısını yazdırma
    print(f"Total number of data: {len(_df)}")

    # Null (eksik) değerleri hesaplama
    null_counts = _df.isnull().sum()
    print("Null values:"," | ".join([f"{column}: {count}" for column, count in null_counts.items()]) + " => Total: ",null_counts.sum())

    # Duygu dağılımını kontrol etme
    try:
        sentiment_counts = _df['sentiment'].value_counts()
        print(f"Sentiment distribution: " + " | ".join([f"{sentiment} : {count} " for sentiment,count in sentiment_counts.items()]))
    except KeyError as err:
        print("The relevant sentiment column could not be found! \n",err)


    # 4. Text Cleaning Function (Metin Temizleme Fonksiyonu)
def Standardize_Review_Text(raw_text):
    """
       Bu fonksiyon metin verisini temizler:
           1. HTML etiketlerini kaldırır
           2. Özel karakterleri temizler
           3. Küçük harfe çevirir (lowercase)
           4. Stopwords (anlamsız kelimeleri) kaldırır
       """

    # HTML etiketlerini temizleme
    text = BeautifulSoup(raw_text, "html.parser").get_text() #HTML etiketleri (<div>,<br> vb. etkietler) temizlendi

    # Harf dışındaki karakterleri kaldırma
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Küçük harfe çevirme ve boşlukları temizleme
    text = text.lower().strip()

    # Kelimelere ayırma
    text = text.split()

    # Stopwords temizliği
    return " ".join([w for w in text if w not in STOP_WORDS])


    # 5. Vectorization Function (Metni Sayısal Veriye Çevirme)
def Vectorize_Data(_df, max_words = 10000, max_len = 200):
    """
    Bu fonksiyon metinleri modelin anlaması için sayısal formata çevirir:
        1. Tokenization: Kelimeleri sayılara dönüştürür
        2. Sequence oluşturma: Cümleleri sayı dizilerine çevirir
        3. Padding: Tüm dizileri aynı uzunluğa getirir (max_len)
    """
    # Tokenizer oluşturma
    tokenizer = Tokenizer(num_words=max_words)

    # Kelime sözlüğünü oluşturma
    tokenizer.fit_on_texts(_df['review'])

    #Cümleyi tokenlara göre sayıya çevirme
    sequences = tokenizer.texts_to_sequences(_df['review'])

    # Padding ile sabit uzunluk verme
    X = pad_sequences(sequences, maxlen=max_len)

    print(f"{len(_df)} yorum {max_len} boyutunda sayılara dönüştürüldü.")

    return X, tokenizer


    # 6. Label Encoding Function (Etiketleri Sayısallaştırma)
def Binary_Mapping_Sentiments(_df):
    """
    Bu fonksiyon duygu etiketlerini sayısal değerlere çevirir:
        - 'positive' → 1
        - 'negative' → 0
    """

    # Etiket eşleme sözlüğü
    label_map = {'positive': 1, 'negative': 0}

    # Sütundaki değerleri sayılara çevirme
    _df['sentiment'] = _df['sentiment'].map(label_map)

    return _df
