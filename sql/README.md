# SmartShield SQL Analytics & Data Warehouse Documentation

This directory contains the production-grade PostgreSQL schema definitions and analytics scripts for the **SmartShield Multi-Model SMS & Email Spam Detection and Analytics Platform**.

---

## 1. Schema Architecture (`schema.sql`)

The database architecture employs a 3NF normalized schema designed for high-throughput messaging workloads and low-latency analytical aggregations:

- **`messages`**: Ingestion store for incoming SMS and Email communications. Contains primary key `message_id`, ground truth `actual_label`, `message_type`, character count metrics, and ingestion timestamp `created_at`.
- **`predictions`**: Stores multi-model classification outputs from both the `Voting Classifier` and `Extra Trees Classifier`, capturing predicted class label, probabilistic `confidence_score`, and prediction execution timestamp.
- **`model_evaluations`**: Tracks historical and versioned model performance telemetry (Accuracy, Precision, Recall, F1-Score, False Positives, False Negatives, Error Rates).

Indexes are established across high-cardinality foreign keys (`message_id`) and analytical dimensions (`message_type`, `actual_label`, `predicted_label`, `created_at`).

---

## 2. Query Hierarchy & Business Value

### Basic Analytics (`basic_analysis.sql`)
- **Total Ingested Volume & Traffic Split**: Establishes baseline scale across channels.
- **Spam vs. Legitimate Proportions**: Quantifies class imbalance to assess false alarm risk.
- **Temporal Ingestion Profiles**: Identifies peak message processing volume by day and month.

### Intermediate Analytics (`intermediate_analysis.sql`)
- **Channel Vulnerability (SMS vs. Email)**: Reveals differences in fraud exposure (e.g. Email phishing campaigns typically exhibit ~29.8% spam concentration vs ~12.5% in SMS).
- **Message Length vs. Spam Classification**: Demonstrates how wordiness correlates with fraudulent intent across channels.
- **High-Risk Keyword Correlation**: Unveils the most discriminative lexical triggers (`free`, `winner`, `urgent`, `prize`).
- **Deduplication Audit**: Discovers syndicated spam campaigns transmitting identical text across multiple recipients.

### Advanced Analytics (`advanced_analysis.sql`)
- **Month-Over-Month (MoM) Growth & Velocity (CTEs + LAG)**: Measures attack growth rate using windowed offsets.
- **Threat Prioritization (ROW_NUMBER / DENSE_RANK)**: Ranks threats by model confidence to route high-risk messages into automatic quarantine.
- **Empirical Confusion Matrix & Error Rates**: Computes True Negative, False Positive, False Negative, and True Positive rates directly inside SQL.
- **Model Consensus vs. Disagreement Analysis**: Cross-joins predictions between the Voting Classifier and Extra Trees Classifier to detect edge cases where models diverge.

### Strategic Business Insights (`business_insights.sql`)
- **Executive Question 1**: Where should cybersecurity and IT teams prioritize filtering investments?
- **Executive Question 2**: Which model offers the safest posture for critical communications by minimizing False Positives (preventing legitimate emails/SMS from being wrongly blocked)?
- **Executive Question 3**: What percentage of threats can be automatically quarantined (>90% confidence) vs. flagged for manual review?
- **Executive Question 4**: How does message verbosity tiering inform rule-based filtering heuristics?

---

## 3. Execution Instructions

### Connecting with `psql`:
```bash
psql -U postgres -d smartshield_db -f sql/schema.sql
psql -U postgres -d smartshield_db -f sql/basic_analysis.sql
psql -U postgres -d smartshield_db -f sql/intermediate_analysis.sql
psql -U postgres -d smartshield_db -f sql/advanced_analysis.sql
psql -U postgres -d smartshield_db -f sql/business_insights.sql
```

### Python / SQLAlchemy Integration:
The application's `src/database.py` executes these queries parameterized and yields Pandas DataFrames for Streamlit and Power BI exports.
