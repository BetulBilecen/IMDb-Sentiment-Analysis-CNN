    # 1. Import Libraries (Kütüphanelerin İçe Aktarılması)
import pandas as pd
import data_loader as dl
from sklearn.model_selection import train_test_split

    # 2. Load Dataset (Veri Setinin Yüklenmesi)
df = pd.read_csv("../data/IMDB Dataset.csv")

    # 3. Preprocessing (Metin Ön İşleme)
df['review'] = df['review'].apply(dl.Standardize_Review_Text)

    # 4. Label Encoding (Etiketleri Sayısallaştırma)
df = dl.Binary_Mapping_Sentiments(df)
y = df['sentiment'].values

    # 5. Vectorization (Metinleri Sayısallaştırma)
X, tokenizer = dl.Vectorize_Data(df)