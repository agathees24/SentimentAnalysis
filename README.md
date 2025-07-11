# Task 2 – Sentiment Analysis with NLP

## 🎯 Objective
Perform sentiment analysis on customer reviews using **Natural Language Processing (NLP)** techniques along with **TF-IDF vectorization** and **Logistic Regression**. The final model evaluates sentiment polarity (positive or negative) based on tweet text data.

---

## 📂 Deliverable
A Jupyter Notebook showcasing:
- Text preprocessing using NLP
- TF-IDF feature extraction
- Model training using Logistic Regression
- Evaluation and visual analysis
- Model saving with `joblib`

---

## 🧠 Key NLP Techniques Used
| Step                  | Methodology                       |
|-----------------------|------------------------------------|
| Cleaning              | Regex-based HTML/link removal     |
| Tokenization          | `ToktokTokenizer` (lightweight)   |
| Stopword Removal      | `nltk.corpus.stopwords`           |
| Lemmatization         | `WordNetLemmatizer`               |
| Feature Extraction    | `TfidfVectorizer` (Scikit-learn)  |
| Classification        | Logistic Regression               |

---

## 📊 Output Visuals
- ☁️ **Word Cloud** of top frequent terms
- 📉 **Confusion Matrix** for model performance
- 📈 **Classification Report** (Precision, Recall, F1)

---

## 🚀 How to Run

1. Open the notebook:


2. Run all cells in order. It will:
- Preprocess the dataset
- Visualize frequent terms
- Train the model
- Evaluate performance

3. Outputs generated:
- `wordcloud.png`
- `confusion_matrix.png`
- `sentiment_model.pkl`

---

## ⚙️ Dependencies

Make sure to install:
```bash
pip install pandas numpy nltk wordcloud scikit-learn seaborn matplotlib joblib
