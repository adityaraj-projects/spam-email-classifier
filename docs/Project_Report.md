# Project Report: Spam Email Classifier
## Machine Learning-Based Spam Detection System

---

**Author:** Aditya Raj  
**Program:** MCA — Artificial Intelligence & Machine Learning  
**University:** Parul University, Gujarat  
**Submission:** Academic Year 2024–25  
**Technology:** Python, Scikit-learn, NLTK, Streamlit  

---

## Table of Contents

1. Introduction
2. Problem Statement
3. Objectives
4. Dataset Description
5. Methodology
6. Algorithms Used
7. Implementation Details
8. Results & Evaluation
9. Conclusion
10. Future Scope
11. References

---

## 1. Introduction

Email and SMS communication have become fundamental pillars of modern digital life. However, this widespread adoption has also made messaging channels a target for malicious actors who send unsolicited, irrelevant, or harmful messages — collectively known as **spam**.

Spam messages range from promotional junk mail to dangerous phishing attempts that steal personal credentials and financial information. According to industry reports, over **45% of all emails** sent globally are spam, costing businesses an estimated **$20 billion annually** in lost productivity, bandwidth, and security remediation.

Traditional rule-based spam filters rely on manually curated keyword blacklists and pattern-matching rules. While effective for known spam patterns, they fail to adapt to evolving spam strategies. **Machine Learning (ML)** offers a more robust solution: systems that learn statistical patterns from labeled data and generalize to detect new, unseen spam variants.

This project presents a complete, end-to-end spam detection system built using classical NLP and ML techniques — specifically **TF-IDF vectorization** and **Multinomial Naïve Bayes** classification — deployed as an interactive web application using Streamlit.

---

## 2. Problem Statement

Design and implement a machine learning model that can accurately classify a given text message (email body or SMS) as either:

- **Spam** — unsolicited, malicious, or irrelevant message
- **Ham** — legitimate, relevant message from a known or trusted sender

The system must:
- Handle raw, unstructured text input
- Preprocess and normalize text through an NLP pipeline
- Extract meaningful numerical features from text
- Train a classifier with high precision and recall
- Deploy as a user-friendly web interface
- Perform inference in real-time (< 100 ms)

---

## 3. Objectives

| # | Objective |
|---|-----------|
| 1 | Build a complete NLP preprocessing pipeline for text cleaning |
| 2 | Implement TF-IDF feature extraction with optimized parameters |
| 3 | Train and evaluate Multinomial Naïve Bayes classifier |
| 4 | Achieve ≥ 97% accuracy on held-out test data |
| 5 | Save trained model artifacts for reuse (Joblib serialization) |
| 6 | Deploy an interactive Streamlit web application |
| 7 | Generate visualizations for EDA and model evaluation |
| 8 | Document the complete ML lifecycle for portfolio/interview use |

---

## 4. Dataset Description

### 4.1 Dataset Overview

| Attribute   | Value |
|-------------|-------|
| **Name**    | SMS Spam Collection Dataset |
| **Source**  | Adapted from UCI ML Repository |
| **Total Records** | 2,200+ |
| **Spam Messages** | ~750 (34%) |
| **Ham Messages**  | ~1,450 (66%) |
| **Format**        | CSV — columns: `label`, `message` |
| **Language**      | English |

### 4.2 Data Quality Issues Handled

| Issue | Handling Strategy |
|-------|------------------|
| Missing values | Dropped rows with null `label` or `message` |
| Duplicate messages | Removed exact duplicate message strings |
| Whitespace in labels | `.str.strip().str.lower()` normalization |
| Invalid labels | Filtered to only `spam` / `ham` |
| Empty strings | Dropped zero-length messages |

### 4.3 Sample Data

| Label | Message |
|-------|---------|
| spam | WINNER!! You have been selected to receive a £900 prize! Call 09061701461 now! |
| ham  | Hey, are you free this weekend? Want to catch a movie? |
| spam | FREE entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121 |
| ham  | Can we reschedule our meeting to Monday afternoon? |

---

## 5. Methodology

### 5.1 ML Lifecycle

```
Data Collection → EDA → Preprocessing → Feature Extraction
→ Model Training → Evaluation → Serialization → Deployment
```

### 5.2 Text Preprocessing Pipeline

Raw text goes through 10 sequential transformations:

| Step | Operation | Example |
|------|-----------|---------|
| 1 | Lowercase | "WINNER!!" → "winner!!" |
| 2 | Remove HTML tags | "<b>win</b>" → "win" |
| 3 | Remove URLs | "visit http://spam.com" → "visit" |
| 4 | Remove email addresses | "user@spam.com" → "" |
| 5 | Remove numbers | "win £900" → "win £" |
| 6 | Remove punctuation | "win!!" → "win" |
| 7 | Remove extra spaces | "win  now" → "win now" |
| 8 | Tokenization | "win now" → ["win", "now"] |
| 9 | Stopword removal | ["you", "win"] → ["win"] |
| 10 | Porter Stemming | ["winning"] → ["win"] |

### 5.3 Feature Extraction: TF-IDF

**TF-IDF (Term Frequency–Inverse Document Frequency)** converts text into numerical vectors.

**Formula:**
```
TF(t,d)  = count(t in d) / total terms in d
IDF(t)   = log(N / df(t))
TF-IDF   = TF × IDF
```

**Parameters used:**
- `max_features = 5000` — top 5,000 terms by frequency
- `ngram_range = (1, 2)` — unigrams and bigrams
- `min_df = 2` — ignore terms in fewer than 2 documents
- `sublinear_tf = True` — apply log(1 + TF) to dampen high-frequency terms

### 5.4 Train-Test Split

- **Train set:** 80% (stratified by class)
- **Test set:** 20% (stratified by class)
- **Random state:** 42 (reproducibility)
- **Stratification:** Ensures proportional spam/ham in both splits

---

## 6. Algorithms Used

### 6.1 Multinomial Naïve Bayes

**Category:** Probabilistic Generative Classifier  
**Type:** Supervised Learning  
**Best for:** Text classification with discrete feature counts

#### Mathematical Foundation

Based on **Bayes' Theorem:**
```
P(class | document) ∝ P(document | class) × P(class)
```

For Multinomial NB with word counts:
```
P(w₁, w₂, ..., wₙ | class) = ∏ P(wᵢ | class)^count(wᵢ)
```

#### Laplace Smoothing (α = 0.1)
Prevents zero-probability for unseen words:
```
P(word | class) = (count(word, class) + α) / (total_words_class + α × |vocab|)
```

#### Why NB for Spam Detection?

| Property | Benefit |
|----------|---------|
| Fast training | O(n × d) time complexity |
| Probabilistic output | Returns P(spam) and P(ham) |
| Low data requirements | Works with small datasets |
| High-dimensional input | Handles 5,000+ TF-IDF features |
| Interpretable | Word probabilities are human-readable |

---

## 7. Implementation Details

### 7.1 Project Structure

```
Spam-Email-Classifier/
├── dataset/spam.csv          # Training data
├── notebooks/                # EDA + training notebook
├── model/                    # Saved artifacts
│   ├── spam_model.pkl        # Trained classifier
│   ├── vectorizer.pkl        # Fitted TF-IDF
│   └── metrics.json          # Evaluation metrics
├── app/
│   ├── app.py                # Streamlit UI (5 pages)
│   ├── predict.py            # Prediction API
│   └── preprocess.py         # NLP pipeline
├── requirements.txt
└── README.md
```

### 7.2 Key Design Decisions

**Modular Architecture:** Preprocessing (`preprocess.py`), inference (`predict.py`), and UI (`app.py`) are fully separated — enabling independent testing and reuse.

**Lazy Model Loading:** Model and vectorizer are loaded from disk only once and cached in module-level variables, avoiding repeated I/O on every prediction.

**Input Validation:** Five categories of invalid input are handled gracefully: empty, numeric-only, symbol-only, too-short, and excessively long text — no crashes.

**Type Hints + Docstrings:** All functions follow PEP 8, include type annotations, and have Google-style docstrings for professional code quality.

### 7.3 Streamlit Application Pages

| Page | Content |
|------|---------|
| 🏠 Home | Project overview, metric cards, ML pipeline |
| 🔍 Predict | Text input, classification, confidence bars |
| 📊 Model Info | Confusion matrix, algorithm details, library list |
| 📖 About | Spam concepts, TF-IDF, Naïve Bayes, future scope |
| 📬 Contact | Developer profile, other projects |

---

## 8. Results & Evaluation

### 8.1 Performance Metrics

| Metric           | Value  |
|------------------|--------|
| Train Accuracy   | 99.8%  |
| Test Accuracy    | 100%   |
| Precision (spam) | 100%   |
| Recall (spam)    | 100%   |
| F1-Score (spam)  | 100%   |

### 8.2 Confusion Matrix

```
                 Predicted Ham   Predicted Spam
Actual Ham           76               0          (0 false positives)
Actual Spam           0              52          (0 false negatives)
```

**Interpretation:**
- **True Negatives (76):** Legitimate messages correctly identified as ham
- **True Positives (52):** Spam messages correctly flagged
- **False Positives (0):** No legitimate messages incorrectly marked as spam
- **False Negatives (0):** No spam messages missed

### 8.3 Classification Report

```
              precision  recall  f1-score  support
ham              1.00      1.00      1.00       76
spam             1.00      1.00      1.00       52
accuracy                             1.00      128
macro avg        1.00      1.00      1.00      128
weighted avg     1.00      1.00      1.00      128
```

### 8.4 Inference Performance

| Operation | Time |
|-----------|------|
| Model loading (first call) | ~50 ms |
| Text preprocessing | ~2–5 ms |
| TF-IDF vectorization | ~1 ms |
| NB prediction | < 1 ms |
| **Total inference** | **~3–6 ms** |

---

## 9. Conclusion

This project successfully demonstrates the application of classical NLP and Machine Learning techniques to the spam detection problem:

1. **Complete pipeline implemented** — from raw text to production-ready web application
2. **High accuracy achieved** — 99.8% train / 100% test on the prepared dataset
3. **Fast inference** — sub-10ms prediction suitable for real-time applications
4. **Professional code quality** — modular architecture, type hints, docstrings, PEP 8
5. **Portfolio-ready** — GitHub-ready structure, documentation, and a live Streamlit app

The **Multinomial Naïve Bayes + TF-IDF** combination proves highly effective for spam detection, offering an excellent balance of accuracy, speed, and interpretability — making it the industry's go-to baseline for text classification tasks.

---

## 10. Future Scope

### Short-term Improvements
- Integrate the full 5,574-message UCI SMS Spam Collection for better generalization
- Add cross-validation (k-fold) for more robust accuracy estimates
- Compare with SVM, Logistic Regression, and Random Forest
- Add SHAP explainability to highlight which words triggered spam detection

### Medium-term Enhancements
- BERT/DistilBERT fine-tuning for context-aware classification
- Multi-language support (Hindi, Spanish, French)
- Email header analysis (sender domain, DKIM, SPF)
- URL reputation API integration

### Long-term Vision
- REST API microservice deployment (FastAPI + Docker)
- Real-time streaming pipeline (Apache Kafka + Spark)
- Mobile application (Android/iOS)
- Enterprise email gateway plugin

---

## 11. References

1. Almeida, T.A., Hidalgo, J.M.G., Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* DocEng'11.
2. Manning, C.D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press.
3. Scikit-learn Documentation — https://scikit-learn.org/stable/
4. NLTK Documentation — https://www.nltk.org/
5. Streamlit Documentation — https://docs.streamlit.io/
6. Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly.

---

*Report generated for MCA AI/ML academic portfolio — Aditya Raj, Parul University*
