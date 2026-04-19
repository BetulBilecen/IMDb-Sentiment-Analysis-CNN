# 🎬 Movie Review Sentiment Analysis: CNN + Attention & Real-Time Web Interface

In this project, I developed a sentiment analysis system that classifies movie and TV series reviews as positive or negative using a CNN + Attention based deep learning model. Reviews are fetched in real-time via the TMDB API across multiple languages, automatically translated into Turkish, and presented through a Streamlit web interface.

---

## 🚀 Project Summary

- **Model Architecture:** CNN + Attention based deep learning model trained on the IMDb dataset
- **Real-Time Analysis:** Movie/series reviews are fetched live via the TMDB API
- **Multi-Language Support:** Reviews are collected in English, Spanish, French, German, and Italian
- **Auto Translation:** Foreign language reviews are automatically translated into Turkish using `deep-translator`
- **Web Interface:** An interactive analysis dashboard built with Streamlit
- **Test Accuracy:** ~%87.27

---

## 🧠 1. Model Architecture

The model consists of multiple layers designed to understand the sentiment behind text:

| Layer | Function |
|---|---|
| Embedding | Converts words into vector representations |
| Conv1D (32 filters) | Learns basic n-gram patterns in the text |
| Conv1D (64 filters) | Captures mid-level semantic features |
| Conv1D (128 filters) | Extracts deep and complex features |
| Attention | Focuses on the most meaningful parts of the text |
| GlobalMaxPooling1D | Compresses all features into a single vector |
| Dense (64) | Performs classification based on learned features |
| Dense (Output) | Outputs a probability score between 0 (negative) and 1 (positive) |

---

## ⚙️ 2. Data Preprocessing

Before training, the following preprocessing steps were applied to the raw IMDb dataset reviews (IMDB Dataset.csv). The same steps are also applied to real-time reviews fetched from the TMDB API during live analysis:

- **HTML Tag Removal:** Raw review text often contains HTML tags which are stripped out
- **Lowercasing:** All text is converted to lowercase for consistency
- **Stopword Removal:** Common words like "the", "is", "and" are removed as they carry no sentiment
- **Tokenization:** Text is converted into sequences of integers
- **Padding:** All sequences are padded to a fixed length of 200 tokens

---

## 📈 3. Training Results

The model was trained with Early Stopping (patience=3) to prevent overfitting. Training stopped at epoch 6.

| Epoch | Training Accuracy | Validation Accuracy |
|---|---|---|
| 1 | %79.76 | %87.27 |
| 2 | %89.92 | %87.97 |
| 3 | %91.97 | %87.79 |
| 4 | %93.65 | %87.11 |
| 5 | %95.31 | %87.06 |
| 6 | %96.39 | %87.09 |

The gap between training and validation accuracy indicates the model began overfitting after epoch 2. Early stopping successfully restored the best weights from epoch 2.

![Training Results](Images/training_results.png)

---

## 🌐 4. Real-Time Analysis Pipeline

```
User enters movie/series name
        ↓
TMDB API searches for the title and retrieves the TMDB ID
        ↓
Reviews are fetched in 5 languages (EN, ES, FR, DE, IT)
        ↓
Reviews are preprocessed and fed into the trained model
        ↓
Model predicts positive/negative sentiment for each review
        ↓
Results are displayed with charts, scores, and Turkish translations
```

---

## 🖥️ 5. Web Interface

The Streamlit interface provides:

- **Metric Cards:** Total review count, positive %, negative %
- **Pie Chart:** Visual sentiment distribution
- **Review Cards:** Sample positive and negative reviews with confidence scores
- **Auto Translation:** Each review is displayed with its Turkish translation

![Web Interface](Images/web_interface.png)

---

## 🛠️ Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/BetulBilecen/TMDB-Sentiment-Analysis-CNN.git

# 2. Install dependencies
pip install tensorflow scikit-learn pandas matplotlib seaborn streamlit requests beautifulsoup4 deep-translator python-dotenv

# 3. Create a .env file in the root directory and add your TMDB API key
TMDB_API_KEY=your_api_key_here

# 4. Run the web interface
cd src
streamlit run app.py
```

---

## 📦 Technologies Used

- **Python** — Core programming language
- **TensorFlow & Keras** — Deep learning model
- **Pandas** — Data loading and manipulation
- **Scikit-Learn** — Train-test split
- **TMDB API** — Real-time review fetching
- **deep-translator** — Automatic translation
- **Streamlit** — Web interface
- **Matplotlib & Seaborn** — Data visualization

---

> I developed this project independently to deepen my understanding of NLP and deep learning. While the documentation is in English for global accessibility, the code comments remain in Turkish as they reflect my original study notes.
