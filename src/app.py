"""
PROJE: IMDb Sentiment Analysis - Görsel Web Arayüzü (Streamlit)

BU SAYFADA NELER YAPILDI?
1. Streamlit Entegrasyonu: Web tabanlı kullanıcı arayüzü oluşturuldu.
2. Mavi/Mor Tema: Özel CSS ile sayfa stilleri tanımlandı.
3. Dinamik Girdi: Kullanıcıdan film/dizi ismi alınarak canlı analiz tetiklenir.
4. Metrik Kartlar: Toplam, pozitif ve negatif yorum oranları kartlarla gösterilir.
5. Pasta Grafiği: Duygu dağılımı görsel olarak sunulur.
6. Yorum Örnekleri: Pozitif ve negatif yorumlar güven skoruyla listelenir.
7. Çeviri Özelliği: Yabancı dildeki yorumlar Türkçeye çevrilir.
"""

import streamlit as st
import live_analysis as la
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import data_loader as dl
from live_analysis import model, tokenizer, pad_sequences
from deep_translator import GoogleTranslator

# ─────────────────────────────────────────────
# 1. Sayfa Konfigürasyonu
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IMDb Sentiment AI",
    page_icon="🎬",
    layout="centered"
)

# Özel CSS — Mavi/Mor Tema
st.markdown("""
    <style>
        .title { font-size: 2.2rem; font-weight: 700; color: #a78bfa; text-align: center; }
        .subtitle { font-size: 1rem; color: #aaaaaa; text-align: center; margin-bottom: 2rem; }
        .metric-box {
            background-color: #1a1a2e;
            border-radius: 12px;
            padding: 1.2rem;
            text-align: center;
            border: 1px solid #4c3d8f;
        }
        .metric-label { font-size: 0.85rem; color: #aaaaaa; margin-bottom: 0.3rem; }
        .metric-value { font-size: 2rem; font-weight: 700; }
        .total-color  { color: #a78bfa; }
        .pos-color    { color: #60a5fa; }
        .neg-color    { color: #818cf8; }
        .review-card {
            background-color: #1a1a2e;
            border-left: 4px solid;
            border-radius: 8px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.6rem;
            font-size: 0.9rem;
            color: #dddddd;
        }
        .translated {
            font-size: 0.8rem;
            color: #a78bfa;
            margin-top: 0.4rem;
            font-style: italic;
        }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 2. Başlık
# ─────────────────────────────────────────────
st.markdown('<div class="title">🎬 IMDb Sentiment Analysis AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Yapay zeka, dünya genelindeki izleyici yorumlarını anlık olarak analiz eder.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 3. Çeviri Yardımcı Fonksiyonu
# ─────────────────────────────────────────────
def Translate_To_Turkish(text: str) -> str:
    """
    Metni otomatik algılayıp Türkçeye çevirir.
    Hata durumunda orijinal metni döndürür.
    """
    try:
        translated = GoogleTranslator(source="auto", target="tr").translate(text[:500])
        return translated
    except Exception:
        return text

# ─────────────────────────────────────────────
# 4. Kullanıcı Girdisi
# ─────────────────────────────────────────────
movie_name = st.text_input("", placeholder="🔍  Film veya dizi adı girin...")

if st.button("🎯  Analiz Et", use_container_width=True):
    if movie_name:
        with st.spinner(f"'{movie_name}' için yorumlar çekiliyor..."):
            raw_reviews = la.Scrape_Reviews(movie_name)

        if raw_reviews:
            with st.spinner("Yapay zeka yorumları analiz ediyor..."):
                result = la.Analyze_Reviews(raw_reviews)

            if result:
                st.divider()

                # ─── Metrik Kartlar ───
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Toplam Yorum</div>
                            <div class="metric-value total-color">{result['total']}</div>
                        </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Pozitif</div>
                            <div class="metric-value pos-color">%{result['pos_ratio']}</div>
                        </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Negatif</div>
                            <div class="metric-value neg-color">%{result['neg_ratio']}</div>
                        </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # ─── Genel Kanı ───
                if result["pos_ratio"] > 60:
                    st.success(f"💙  GENEL KANI: **{movie_name}** izleyiciler tarafından sevilmektedir, bir şans verin derim!😉")
                elif result["pos_ratio"] > 40:
                    st.warning(f"⚖️  GENEL KANI: İzleyiciler **{movie_name}** konusunda ikiye bölünmüş durumda.🔍")
                else:
                    st.error(f"🍿  GENEL KANI: **{movie_name}** için eleştiriler pek iç açıcı değil. 🙇")

                st.divider()

                # ─── Pasta Grafiği ───
                st.subheader("📊 Duygu Dağılımı")
                fig, ax = plt.subplots(figsize=(5, 5))
                fig.patch.set_facecolor("#0e1117")
                ax.set_facecolor("#0e1117")

                sizes = [result["pos_count"], result["neg_count"]]
                colors = ["#60a5fa", "#818cf8"]
                explode = (0.05, 0.05)
                wedge_props = {"linewidth": 2, "edgecolor": "#0e1117"}

                ax.pie(
                    sizes,
                    explode=explode,
                    colors=colors,
                    autopct="%1.1f%%",
                    startangle=140,
                    wedgeprops=wedge_props,
                    textprops={"color": "white", "fontsize": 13}
                )

                legend_patches = [
                    mpatches.Patch(color="#60a5fa", label=f"Pozitif ({result['pos_count']})"),
                    mpatches.Patch(color="#818cf8", label=f"Negatif ({result['neg_count']})")
                ]
                ax.legend(handles=legend_patches, loc="lower center",
                         bbox_to_anchor=(0.5, -0.08), ncol=2,
                         frameon=False, fontsize=11,
                         labelcolor="white")

                st.pyplot(fig)
                st.divider()

                # ─── Yorum Örnekleri ───
                st.subheader("💬 Yorum Örnekleri")

                cleaned = [dl.Standardize_Review_Text(r) for r in raw_reviews]
                X_live = pad_sequences(tokenizer.texts_to_sequences(cleaned), maxlen=200)
                predictions = model.predict(X_live, verbose=0)

                pos_reviews = [(raw_reviews[i], float(predictions[i]))
                               for i in range(len(raw_reviews)) if predictions[i] > 0.5]
                neg_reviews = [(raw_reviews[i], float(predictions[i]))
                               for i in range(len(raw_reviews)) if predictions[i] <= 0.5]

                col_pos, col_neg = st.columns(2)

                with col_pos:
                    st.markdown("**💙 Pozitif Yorumlar**")
                    shown = 0
                    for review, score in pos_reviews:
                        if shown >= 3:
                            break
                        preview = review[:200] + "..." if len(review) > 200 else review
                        translated = Translate_To_Turkish(preview)
                        st.markdown(f"""
                            <div class="review-card" style="border-color:#60a5fa">
                                {preview}
                                <div class="translated">🌐 {translated}</div>
                                <small style="color:#60a5fa">Güven: %{round(score*100, 1)}</small>
                            </div>
                        """, unsafe_allow_html=True)
                        shown += 1

                with col_neg:
                    st.markdown("**💜 Negatif Yorumlar**")
                    shown = 0
                    for review, score in neg_reviews:
                        if shown >= 3:
                            break
                        preview = review[:200] + "..." if len(review) > 200 else review
                        translated = Translate_To_Turkish(preview)
                        st.markdown(f"""
                            <div class="review-card" style="border-color:#818cf8">
                                {preview}
                                <div class="translated">🌐 {translated}</div>
                                <small style="color:#818cf8">Güven: %{round((1-score)*100, 1)}</small>
                            </div>
                        """, unsafe_allow_html=True)
                        shown += 1

        else:
            st.error("❌ Film bulunamadı veya yorum çekilemedi.")
    else:
        st.info("Lütfen bir film veya dizi adı girin.")