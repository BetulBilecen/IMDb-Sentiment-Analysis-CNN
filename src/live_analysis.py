"""
PROJE: IMDb Sentiment Analysis - Canlı Analiz Motoru
"""

import os
import requests
import pickle
import tensorflow as tf
import data_loader as dl
from dotenv import load_dotenv

# .env dosyasından API key yükle
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

# PyCharm Referans Çözümü
load_model = tf.keras.models.load_model
pad_sequences = tf.keras.preprocessing.sequence.pad_sequences

# Desteklenen diller — daha fazla yorum çekmek için
LANGUAGES = ["en-US", "es-ES", "fr-FR", "de-DE", "it-IT"]

# ─────────────────────────────────────────────
# 1. Model ve Tokenizer Yükleme
# ─────────────────────────────────────────────
try:
    model = load_model("imdb_sentiment_model1.keras")
    with open("tokenizer.pickle", "rb") as handle:
        tokenizer = pickle.load(handle)
    print("Model ve Tokenizer başarıyla yüklendi.")
except Exception as e:
    print(f"Yükleme Hatası: {e}")
    model, tokenizer = None, None


# ─────────────────────────────────────────────
# 2. TMDB ile Film Arama
# ─────────────────────────────────────────────
def Get_TMDB_ID(movie_name: str) -> tuple[str, str] | None:
    """
    Film adına göre TMDB ID ve media_type döndürür.
    Türkçe film adlarını da destekler.
    """
    if not TMDB_API_KEY:
        print("HATA: TMDB_API_KEY bulunamadı. .env dosyasını kontrol et.")
        return None

    try:
        url = "https://api.themoviedb.org/3/search/multi"
        params = {
            "api_key": TMDB_API_KEY,
            "query": movie_name,
            "language": "tr-TR",
        }
        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            print(f"TMDB API Hatası: {response.status_code}")
            return None

        results = response.json().get("results", [])
        if not results:
            print(f"Film bulunamadı: '{movie_name}'")
            return None

        top_result = results[0]
        tmdb_id = str(top_result.get("id"))
        tv_or_film = top_result.get("media_type", "movie")
        title = top_result.get("title") or top_result.get("name")
        print(f"Bulundu: '{title}' → TMDB ID: {tmdb_id}, Tür: {tv_or_film}")

        return tmdb_id, tv_or_film

    except Exception as e:
        print(f"TMDB Arama Hatası: {e}")
        return None


# ─────────────────────────────────────────────
# 3. Çok Dilli Yorum Çekme
# ─────────────────────────────────────────────
def Fetch_Reviews_For_Language(tmdb_id: str, tv_or_film: str, language: str) -> list[str]:
    """
    Belirli bir dildeki tüm yorumları sayfalayarak çeker.
    """
    reviews = []
    page = 1

    while True:
        url = f"https://api.themoviedb.org/3/{tv_or_film}/{tmdb_id}/reviews"
        params = {
            "api_key": TMDB_API_KEY,
            "language": language,
            "page": page,
        }
        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            break

        data = response.json()
        results = data.get("results", [])

        if not results:
            break

        for review in results:
            content = review.get("content", "").strip()
            if len(content) > 20:
                reviews.append(content)

        total_pages = data.get("total_pages", 1)
        if page >= total_pages:
            break
        page += 1

    return reviews


def Scrape_Reviews(movie_name: str) -> list[str] | None:
    """
    TMDB'den birden fazla dilde yorum çeker ve birleştirir.
    Tekrar eden yorumları filtreler.
    """
    # 3.1. TMDB ID'sini al
    result = Get_TMDB_ID(movie_name)
    if not result:
        return None

    tmdb_id, tv_or_film = result
    all_reviews = []
    seen = set()  # Tekrar eden yorumları engellemek için

    # 3.2. Her dil için yorum çek
    for lang in LANGUAGES:
        lang_reviews = Fetch_Reviews_For_Language(tmdb_id, tv_or_film, lang)
        for review in lang_reviews:
            # İlk 100 karakter ile tekrar kontrolü yap
            key = review[:100]
            if key not in seen:
                seen.add(key)
                all_reviews.append(review)
        print(f"{lang} → {len(lang_reviews)} yorum çekildi.")

    print(f"Toplam benzersiz yorum sayısı: {len(all_reviews)}")
    return all_reviews if all_reviews else None


# ─────────────────────────────────────────────
# 4. Tahmin Fonksiyonu
# ─────────────────────────────────────────────
def Analyze_Reviews(raw_reviews: list[str]) -> dict | None:
    """
    Ham yorum listesini alır, temizler ve modelle tahmin yapar.
    """
    if not raw_reviews or model is None or tokenizer is None:
        return None

    cleaned = [dl.Standardize_Review_Text(r) for r in raw_reviews]
    X_live = pad_sequences(
        tokenizer.texts_to_sequences(cleaned),
        maxlen=200
    )
    predictions = model.predict(X_live, verbose=0)

    pos_count = sum(1 for p in predictions if p > 0.5)
    neg_count = len(raw_reviews) - pos_count
    pos_ratio = (pos_count / len(raw_reviews)) * 100

    return {
        "total": len(raw_reviews),
        "pos_count": pos_count,
        "neg_count": neg_count,
        "pos_ratio": round(pos_ratio, 2),
        "neg_ratio": round(100 - pos_ratio, 2),
    }