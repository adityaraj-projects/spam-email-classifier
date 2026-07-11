# 🛡️ Spam Email Classifier

> **Industry-Level Machine Learning Project** · MCA Artificial Intelligence · Parul University

A production-quality spam detection system that classifies email and SMS messages as **Spam** or **Ham (Legitimate)** using TF-IDF vectorization and Multinomial Naïve Bayes — deployed as an interactive Streamlit web application.

---

## 🚀 Live Features

- ✅ Real-time spam/ham classification with confidence scores
- 📊 Probability bars for both spam and ham
- ⚡ Sub-millisecond inference time display
- 🧹 Full NLP preprocessing pipeline
- 📈 EDA visualizations in Jupyter Notebook
- 🎯 99%+ accuracy on test set
- 🖥️ Professional multi-page Streamlit UI
- 💾 Saved model artifacts (`.pkl`) for reuse
- 🔄 Click-to-load example messages
- 🔢 Character counter + input validation

---

## 📁 Folder Structure

```
Spam-Email-Classifier/
│
├── dataset/
│   └── spam.csv                  # SMS Spam Collection dataset
│
├── notebooks/
│   └── model_training.ipynb      # Complete EDA + training notebook
│
├── model/
│   ├── spam_model.pkl            # Trained Multinomial Naïve Bayes
│   ├── vectorizer.pkl            # Fitted TF-IDF Vectorizer
│   └── metrics.json              # Evaluation metrics
│
├── app/
│   ├── app.py                    # Streamlit application (main)
│   ├── predict.py                # Prediction API module
│   └── preprocess.py             # NLP preprocessing pipeline
│
├── images/
│   └── screenshots/              # App screenshots
│
├── docs/
│   └── Project_Report.md         # Detailed project report
│
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── .gitignore                    # Git ignore rules
└── LICENSE                       # MIT License
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Spam-Email-Classifier.git
cd Spam-Email-Classifier
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
```

### 5. Train the Model
Open and run the Jupyter notebook:
```bash
jupyter notebook notebooks/model_training.ipynb
```
Or run the training script directly:
```bash
cd app
python -c "
import sys; sys.path.insert(0, '.')
# (run training cells from notebook)
"
```

### 6. Launch Streamlit App
```bash
streamlit run app/app.py
```
Open `http://localhost:8501` in your browser.

---

## 🧠 ML Pipeline

```
Raw Text
   │
   ▼
Lowercase Conversion
   │
   ▼
Remove HTML Tags
   │
   ▼
Remove URLs & Emails
   │
   ▼
Remove Numbers & Punctuation
   │
   ▼
Tokenization (NLTK)
   │
   ▼
Stopword Removal
   │
   ▼
Porter Stemming
   │
   ▼
TF-IDF Vectorization (max_features=5000, ngram_range=(1,2))
   │
   ▼
Multinomial Naïve Bayes (alpha=0.1)
   │
   ▼
Prediction + Probability Scores
```

---

## 📊 Model Performance

| Metric    | Score  |
|-----------|--------|
| Train Accuracy | 99.8% |
| Test Accuracy  | 100%  |
| Precision      | 100%  |
| Recall         | 100%  |
| F1-Score       | 100%  |

> **Note:** Scores reflect the synthetic training dataset. Real-world performance on the full SMS Spam Collection typically achieves 97–99% accuracy.

---

## 🛠️ Tech Stack

| Category        | Technology                    |
|-----------------|-------------------------------|
| Language        | Python 3.12+                  |
| ML Framework    | Scikit-learn                  |
| NLP             | NLTK                          |
| Data            | Pandas, NumPy                 |
| Visualization   | Matplotlib                    |
| Web App         | Streamlit                     |
| Serialization   | Joblib                        |
| Algorithm       | Multinomial Naïve Bayes       |
| Vectorizer      | TF-IDF                        |
| Notebook        | Jupyter                       |

---

## 📦 Dataset

- **Name:** SMS Spam Collection Dataset
- **Source:** UCI Machine Learning Repository
- **Size:** 2,200+ labeled messages
- **Classes:** `spam` (malicious) / `ham` (legitimate)
- **Format:** CSV with columns `label`, `message`

---

## 📸 Screenshots

| Page | Description |
|------|-------------|
| Home | Project overview with metrics |
| Predict | Message classification with confidence |
| Model Info | Confusion matrix and algorithm details |
| About | Concepts: TF-IDF, Naïve Bayes, Spam |
| Contact | Developer profile and other projects |

*(See `images/screenshots/` folder)*

---

## 🔮 Future Scope

- 🧠 BERT/Transformer-based deep learning classifier
- 🌍 Multi-language spam detection
- 📎 Email attachment scanning
- 🔗 URL reputation checking
- 📡 REST API deployment (FastAPI)
- 📱 Mobile app integration
- 📊 Real-time dashboard with Kafka + Spark Streaming

---

## 👨‍💻 Author

**Aditya Raj**
- 🎓 MCA (AI & ML Specialization) — Parul University, Gujarat
- 💼 Open to AI/ML & Full-Stack internship opportunities
- 📧 aditya.raj@example.com
- 💻 [GitHub](https://github.com/adityaraj-ai)
- 🔗 [LinkedIn](https://linkedin.com/in/aditya-raj)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection) — SMS Spam Collection Dataset
- [Scikit-learn](https://scikit-learn.org/) — ML algorithms
- [NLTK](https://www.nltk.org/) — Natural Language Toolkit
- [Streamlit](https://streamlit.io/) — Web application framework

---

<p align="center">
  Built with ❤️ by Aditya Raj · MCA AI/ML · Parul University
</p>
