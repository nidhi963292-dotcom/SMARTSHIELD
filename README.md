# SmartShield – Multi-Model SMS & Email Spam Detection and Analytics Platform

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-red.svg)](https://streamlit.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-blue.svg)](https://www.postgresql.org/)
[![Power BI](https://img.shields.io/badge/Power_BI-Desktop-yellow.svg)](https://powerbi.microsoft.com/)
[![Tests Passing](https://img.shields.io/badge/Pytest-21%20Passed-brightgreen.svg)](https://docs.pytest.org/)

**SmartShield** is an enterprise-grade, end-to-end multi-model machine learning, SQL analytics, and business intelligence platform designed to detect, classify, and analyze fraudulent communications across **SMS text messages** and **corporate emails**.

Rebuilt from scratch with rigorous data leakage prevention, the platform integrates **Scikit-learn soft ensembles, Extra Trees classifiers, an NLTK NLP pipeline, a normalized PostgreSQL data warehouse, complex windowed SQL queries, an interactive 4-page Power BI dashboard, and a full-featured Streamlit web application**.

---

## 📑 Table of Contents
1. [Platform Architecture](#1-platform-architecture)
2. [Datasets & Data Ingestion](#2-datasets--data-ingestion)
3. [Data Cleaning & Exploratory Data Analysis (EDA)](#3-data-cleaning--exploratory-data-analysis-eda)
4. [NLP Preprocessing Pipeline](#4-nlp-preprocessing-pipeline)
5. [Machine Learning Models & Evaluation Results](#5-machine-learning-models--evaluation-results)
6. [PostgreSQL Schema & SQL Analytics Hierarchy](#6-postgresql-schema--sql-analytics-hierarchy)
7. [Power BI Interactive Analytics Dashboard](#7-power-bi-interactive-analytics-dashboard)
8. [Streamlit Web Application Guide](#8-streamlit-web-application-guide)
9. [Automated Testing & Quality Assurance](#9-automated-testing--quality-assurance)
10. [Setup & Public Deployment Guide](#10-setup--public-deployment-guide)

---

## 1. Platform Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Dual-Channel Ingestion"]
        SMS[UCI SMS Spam Collection\n5,572 records]
        Email[Enron Email Spam Corpus\n5,171 records]
    end

    subgraph Cleaning["2. Data Cleaning & Normalization"]
        Dedupe[Deduplication & Null Stripping]
        Standardize[Label Harmonization: Spam / Legitimate]
        Consolidate[Consolidated Corpus: 10,051 distinct records]
    end

    subgraph NLP["3. NLTK Feature Engineering"]
        Tokenize[NLTK word_tokenize]
        Stem[PorterStemmer + Stopwords Elimination]
        TFIDF[TF-IDF Vectorizer\nFitted strictly on X_train]
    end

    subgraph Modeling["4. Multi-Model Inference"]
        Voting[Voting Classifier\nSoft Ensemble: MNB + SVC + RF]
        ExtraTrees[Extra Trees Classifier\n100 Randomized Decision Trees]
    end

    subgraph Storage["5. Relational Data Warehouse"]
        PG[(PostgreSQL / SQLite Storage\nmessages, predictions, model_evaluations)]
        SQL[Advanced SQL Analytics\nCTEs, Window Functions, LAG, RANK]
    end

    subgraph UI["6. Consumption Layer"]
        Streamlit[Streamlit Web Application\nReal-time & Bulk CSV Analysis]
        PowerBI[Power BI Desktop\n4-Page Executive Dashboard]
    end

    SMS & Email --> Dedupe --> Standardize --> Consolidate
    Consolidate --> Tokenize --> Stem --> TFIDF
    TFIDF --> Voting & ExtraTrees
    Voting & ExtraTrees --> PG --> SQL
    PG --> Streamlit & PowerBI
```

---

## 2. Datasets & Data Ingestion

The platform combines two benchmark real-world corpora:

1. **SMS Spam Collection (UCI Machine Learning Repository)**:
   - **Records**: 5,572 raw text messages.
   - **Source**: Almeida et al. (2011), UCI ML Repository.
   - **Label Distribution**: 4,825 Legitimate (Ham), 747 Spam.
2. **Enron Email Spam/Ham Corpus**:
   - **Records**: 5,171 raw email communications.
   - **Source**: Metsis et al. (2006), Enron Public Corpus.
   - **Label Distribution**: 3,672 Legitimate (Ham), 1,499 Spam.

Both datasets are programmatically acquired, verified, and archived via `src/data_collection.py`.

---

## 3. Data Cleaning & Exploratory Data Analysis (EDA)

The data cleaning pipeline (`src/data_cleaning.py`) guarantees data integrity and eliminates leakage:
- **Missing Value Handling**: Removed all null and empty records.
- **Deduplication**: 414 duplicate SMS records and 262 duplicate Email records were identified and purged.
- **Label Standardization**: Standardized all inputs to binary numeric (`0` = Legitimate, `1` = Spam) and categorical labels (`Legitimate`, `Spam`).
- **Feature Engineering**: Generated `char_count`, `word_count`, and `sentence_count` metrics.
- **Clean Consolidated Dataset**: **10,051 unique messages** (7,948 Legitimate, 2,103 Spam, 20.92% overall spam rate).

### Key EDA Insights (`reports/eda_plots/`)
- **Class Imbalance**: Legitimate communications comprise 79.08% of total volume, reflecting real-world enterprise distributions.
- **Channel Vulnerability**: Email presents a substantially higher spam risk (**29.86%**) compared to SMS (**12.45%**).
- **Verbosity Difference**: SMS spam averages 138 characters (compact and urgent), whereas Email spam averages 1,046 characters (elaborate headers and body lures).
- **Top Discriminative Spam Keywords**: `free`, `claim`, `winner`, `urgent`, `prize`, `call`, `guaranteed`.

---

## 4. NLP Preprocessing Pipeline

The NLP engine (`src/preprocessing.py`) recreates the NLTK workflow:
1. **Case Folding**: Standardizes all characters to lowercase.
2. **Sanitization**: Strips raw HTML tags, hyperlinks, URLs, and non-printable characters.
3. **Tokenization**: NLTK `word_tokenize`.
4. **Punctuation & Special Character Removal**: Filters out symbols while preserving alphanumeric word tokens.
5. **Stop-word Removal**: Eliminates standard English stop-words from NLTK.
6. **Stemming**: Applies NLTK `PorterStemmer` to reduce inflected forms to their morphological root (e.g. *winning*, *winner*, *wins* $\rightarrow$ *win*).
7. **TF-IDF Vectorization**: Sublinear term frequency scaling with $(1, 2)$-gram range, bounded at 5,000 max features.

> **Important Data Leakage Safeguard**: The TF-IDF transformer is **fitted strictly on the 80% training partition (`X_train`)**. The fitted transformer is then used to transform validation, test, and future inference payloads.

---

## 5. Machine Learning Models & Evaluation Results

Two machine learning architectures were trained on an 80/20 stratified split (8,040 training samples, 2,011 test samples) and validated via 5-Fold Stratified Cross-Validation:

### Model 1: Voting Classifier (Soft Ensemble)
- **Base Estimators**:
  - `MultinomialNB(alpha=0.2)` – High-precision Bayesian text classifier.
  - `SVC(kernel='sigmoid', gamma=1.0, probability=True)` – Margin separation in high-dimensional TF-IDF space.
  - `RandomForestClassifier(n_estimators=100, max_depth=30)` – Non-linear decision forest.
- **Voting Strategy**: Soft voting (weighted class probabilities for confidence estimation).

### Model 2: Extra Trees Classifier
- **Architecture**: `ExtraTreesClassifier(n_estimators=100, min_samples_split=2, random_state=42)` – Extremely randomized trees delivering high variance reduction and fast inference.

### Empirical Evaluation Benchmark (Held-Out Test Set)

| Metric | Voting Classifier | Extra Trees Classifier | Winner |
| :--- | :--- | :--- | :--- |
| **Accuracy** | **95.87%** | **96.22%** | **Extra Trees** |
| **Precision (Spam)** | **94.01%** | **95.28%** | **Extra Trees** |
| **Recall (Sensitivity)** | **85.75%** | **86.22%** | **Extra Trees** |
| **F1-Score** | **89.69%** | **90.52%** | **Extra Trees** |
| **5-Fold Stratified CV** | **95.83% ± 0.42%** | **95.76% ± 0.51%** | Statistical Parity |
| **True Negatives (TN)** | 1,566 | 1,571 | Extra Trees |
| **False Positives (FP - False Alarms)** | 23 | **18** | **Extra Trees (-21.7% false alarms)** |
| **False Negatives (FN - Missed Spam)** | 60 | **58** | **Extra Trees** |
| **True Positives (TP)** | 362 | 364 | Extra Trees |
| **False Positive Rate (FPR)** | 1.45% | **1.13%** | **Extra Trees** |
| **False Negative Rate (FNR)** | 14.25% | **13.78%** | **Extra Trees** |

**Conclusion**: **Extra Trees Classifier** achieves the highest overall accuracy (96.22%), precision (95.28%), and F1-score (90.52%), while drastically lowering false positives by **21.7%**.

---

## 6. PostgreSQL Schema & SQL Analytics Hierarchy

SmartShield implements a normalized 3NF PostgreSQL schema (`sql/schema.sql`) with explicit primary keys, foreign-key cascades, check constraints, and B-Tree indexes:

```sql
messages (message_id PK, message_text, message_type, actual_label, char_count, created_at)
predictions (prediction_id PK, message_id FK, model_name, predicted_label, confidence_score, predicted_at)
model_evaluations (evaluation_id PK, model_name, accuracy, precision, recall, f1_score, false_positive_count, false_negative_count, evaluation_date)
```

### SQL Query Suites (`sql/`):
- **`basic_analysis.sql`**: Baseline ingestion volume, spam counts, percentages, and daily/monthly aggregations.
- **`intermediate_analysis.sql`**: Cross-tabulations (SMS vs Email spam rates), character length correlations, high-risk keyword pattern matching, and deduplication scans.
- **`advanced_analysis.sql`**:
  - Month-over-Month attack growth velocity utilizing **CTEs** and **`LAG()`** window functions.
  - Threat prioritization ranking utilizing **`ROW_NUMBER()`** and **`DENSE_RANK()`**.
  - In-database confusion matrix calculation generating empirical FPR, FNR, and accuracy.
  - Multi-model consensus and disagreement joining.
- **`business_insights.sql`**: Answers 5 executive business inquiries concerning risk exposure, false positive impacts, and confidence triage.

---

## 7. Power BI Interactive Analytics Dashboard

A four-page executive reporting suite has been designed for Microsoft Power BI Desktop (`powerbi/`):

- **Page 1: Executive Overview**: KPI scorecard band, class balance donut chart, message volume by channel, and channel risk gauges.
- **Page 2: Spam Trends & Lexical Insights**: Daily and monthly attack velocity lines, character length distribution tiers, and top discriminative spam keywords.
- **Page 3: Model Performance Benchmark**: Side-by-side bar charts comparing Voting Classifier vs Extra Trees, interactive confusion matrices, and false positive trade-off analysis.
- **Page 4: Live Message Intelligence & Prediction Audit**: Detailed searchable data grid with conditional formatting, confidence score bars, and discrepancy filters.

Detailed documentation:
- [`powerbi/dax_measures.md`](powerbi/dax_measures.md) – Every DAX measure, formula, and business purpose.
- [`powerbi/dashboard_setup.md`](powerbi/dashboard_setup.md) – Step-by-step setup, relational star schema modeling, and page configuration.

---

## 8. Streamlit Web Application Guide

Launch the multi-page web application locally:
```bash
streamlit run app.py
```

### Application Sections:
1. **🏠 Home Dashboard**: System-wide telemetry, KPIs, and operational workflow diagrams.
2. **🔍 Single Message Detection**: Test SMS or Email text in real-time with confidence scoring, model selection, trigger keyword highlights, and database audit logging.
3. **📁 Bulk CSV Analysis**: High-throughput batch classification with auto-detected text columns, data validation, clean preview tables, and one-click CSV results export.
4. **📜 Prediction History**: Live SQL-driven search and filter interface to audit stored classifications by channel, model, or label.
5. **⚖️ Model Comparison**: Visual benchmark displays, interactive Plotly comparison charts, and confusion matrix heatmaps.
6. **📊 Analytics Dashboard**: Interactive Plotly visualizations exploring class balance, channel distributions, and length histograms.
7. **ℹ️ About SmartShield**: Architectural overview, technical stack documentation, and team information.

---

## 9. Automated Testing & Quality Assurance

SmartShield includes comprehensive automated tests using `pytest` covering all system modules:

```bash
python -m pytest tests/ -v
```

### Test Coverage (21 Automated Tests):
- `tests/test_cleaning.py`: Missing value filtering, whitespace standardization, text length feature generation, deduplication, and schema integrity.
- `tests/test_preprocessing.py`: Lowercase folding, punctuation stripping, stop-word elimination, Porter stemming, edge-case null handling, and TF-IDF construction.
- `tests/test_models.py`: Model deserialization, inference outputs, confidence calibration, probability checks, and bulk predictions.
- `tests/test_database.py`: Table DDL execution, message and prediction insertions, parameterized filter queries, KPI aggregation, and Power BI CSV dataset exports.
- `tests/test_bulk_analysis.py`: CSV file parsing, dynamic text column detection, invalid row filtering, and batch classification summary accuracy.

---

## 10. Setup & Public Deployment Guide

### Local Environment Setup
```bash
# 1. Clone repository
git clone https://github.com/your-username/smartshield.git
cd smartshield

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env with your PostgreSQL credentials (or use SQLite fallback automatically)

# 5. Initialize database & seed benchmark records
python -m src.database

# 6. Run automated test suite
python -m pytest tests/

# 7. Start Streamlit web application
streamlit run app.py
```

### Public Cloud Deployment (Streamlit Community Cloud)
1. Push this repository to GitHub.
2. Log in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **New App**, select your repository, branch (`main`), and main file path (`app.py`).
4. In **Advanced Settings -> Secrets**, add your production PostgreSQL credentials:
   ```toml
   DB_HOST = "your-managed-db-host.com"
   DB_PORT = "5432"
   DB_NAME = "smartshield_db"
   DB_USER = "your_db_user"
   DB_PASSWORD = "your_secure_password"
   ```
5. Click **Deploy**! The app will automatically connect to your managed database or use the self-contained SQLite engine.

---

## 🛡️ License & Acknowledgements
- **License**: MIT Open Source License.
- **Datasets**: UCI Machine Learning Repository (SMS Spam Collection) & Enron Email Spam Corpus.
- **Core Technologies**: Python, Scikit-learn, NLTK, PostgreSQL, SQLAlchemy, Power BI, Streamlit, Plotly.
