# SmartShield Power BI Four-Page Dashboard Implementation Guide

This guide provides complete instructions for constructing the executive **SmartShield Multi-Model Spam Detection & Analytics Platform** interactive dashboard in Microsoft Power BI Desktop.

---

## 1. Data Connection & Modeling Setup

### Data Source Options

#### Option A: Direct PostgreSQL Connection
1. Open Power BI Desktop -> **Get Data** -> **PostgreSQL Database**.
2. **Server**: `localhost:5432` (or remote PostgreSQL host).
3. **Database**: `smartshield_db`.
4. **Data Connectivity mode**: **Import** (recommended for DAX calculated measures and high performance).
5. Select tables:
   - `public.messages` -> Rename to `dim_messages`
   - `public.predictions` -> Rename to `fact_predictions`
   - `public.model_evaluations` -> Rename to `dim_model_evaluations`

#### Option B: Clean Pre-Exported CSV Files (Instant Local Load)
1. In Power BI Desktop -> **Get Data** -> **Text/CSV**.
2. Navigate to `<Project_Directory>/data/exports/`:
   - `dim_messages.csv`
   - `fact_predictions.csv`
   - `dim_model_evaluations.csv`

### Power Query Transformations
1. In `dim_messages`:
   - Ensure `created_at` is typed as **Date/Time**.
   - Ensure `char_count` is typed as **Whole Number**.
   - Add custom column `Word Count`: `List.Count(Text.Split([message_text], " "))`.
2. In `fact_predictions`:
   - Ensure `confidence_score` is typed as **Decimal Number** (`0.0000`).
   - Ensure `predicted_at` is typed as **Date/Time**.
3. In `dim_model_evaluations`:
   - Set `accuracy`, `precision`, `recall`, `f1_score`, `false_positive_rate`, `false_negative_rate` to **Percentage** format (`0.0%`).

### Relational Schema Diagram
In the **Model View**, construct the following Star Schema:
- `dim_messages[message_id]` `1 <--- *` `fact_predictions[message_id]`
  - Cardinality: **One to Many (1:*)**
  - Cross filter direction: **Single**
- `dim_model_evaluations`: Independent reference dimension table for benchmark scorecards.

---

## 2. Dashboard Layout & Visualizations Specification

### PAGE 1 – Executive Overview
**Objective**: Provide senior leadership with a consolidated snapshot of message traffic, fraud exposure, and channel distribution.

1. **Top KPI Scorecard Band** (6 Card Visuals):
   - **Card 1**: `Total Messages Analysed` (`10,051` or active database sample)
   - **Card 2**: `Total Spam Messages` (Fraud incidents)
   - **Card 3**: `Total Legitimate Messages` (Clean communications)
   - **Card 4**: `Spam Percentage` (`20.9%`)
   - **Card 5**: `SMS Count` (`5,158`)
   - **Card 6**: `Email Count` (`4,893`)
2. **Left Visual - Donut Chart**:
   - Title: `Class Distribution (Spam vs. Legitimate)`
   - Legend: `dim_messages[actual_label]`
   - Values: `[Total Messages Analysed]`
   - Colors: Legitimate (`#2ECC71` Green), Spam (`#E74C3C` Red)
3. **Center Visual - Clustered Column Chart**:
   - Title: `Message Volume by Channel & Category`
   - X-Axis: `dim_messages[message_type]`
   - Y-Axis: `[Total Messages Analysed]`
   - Legend: `dim_messages[actual_label]`
4. **Right Visual - Gauge / 100% Stacked Bar**:
   - Title: `Spam Incident Rate by Channel`
   - Shows SMS Spam Rate (~12.5%) vs Email Spam Rate (~29.9%)
5. **Global Slicers**:
   - Date Range Slicer (`created_at`)
   - Channel Slicer (`dim_messages[message_type]`: All / SMS / Email)

---

### PAGE 2 – Spam Trends & Lexical Insights
**Objective**: Detect temporal shifts in attack velocity and examine lexical triggers and verbosity patterns.

1. **Top Visual - Area / Line Chart**:
   - Title: `Attack Velocity & Ingestion Trends Over Time`
   - X-Axis: `dim_messages[created_at]` (Hierarchy: Month / Date)
   - Y-Axis: `[Total Spam Messages]` vs `[Total Legitimate Messages]`
2. **Bottom-Left Visual - Histogram / Clustered Column Chart**:
   - Title: `Message Length Spread (Character Count Tiers)`
   - X-Axis: Grouped bins (`<100`, `100-300`, `301-1000`, `>1000` chars)
   - Y-Axis: Message Count
   - Legend: `dim_messages[actual_label]`
3. **Bottom-Right Visual - Word Cloud / Ranked Bar Chart**:
   - Title: `Top Discriminative Spam Keywords`
   - Terms: `free`, `claim`, `winner`, `prize`, `urgent`, `call`, `guaranteed`
   - Frequency count and spam correlation percentage

---

### PAGE 3 – Multi-Model Performance Benchmark
**Objective**: Compare Voting Classifier vs. Extra Trees Classifier across production reliability metrics.

1. **Model KPI Comparison Cards** (2 Columns for Voting vs Extra Trees):
   - Voting Classifier: Accuracy `95.87%`, Precision `94.01%`, Recall `85.75%`, F1-Score `89.69%`
   - Extra Trees Classifier: Accuracy `96.22%`, Precision `95.28%`, Recall `86.22%`, F1-Score `90.52%`
2. **Center Visual - Grouped Bar Chart**:
   - Title: `Metric Comparison: Voting Classifier vs. Extra Trees`
   - X-Axis: Metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`)
   - Y-Axis: Score (`0% - 100%`)
   - Legend: `dim_model_evaluations[model_name]`
3. **Confusion Matrix Visuals (Matrix Table Visual)**:
   - Rows: Actual Label (`Legitimate`, `Spam`)
   - Columns: Predicted Label (`Legitimate`, `Spam`)
   - Values: Count of Messages
   - Annotations: Highlight True Negatives (`TN`), False Positives (`FP`), False Negatives (`FN`), True Positives (`TP`)
4. **False Positive & Error Rate Callout Box**:
   - False Positive Rate: Voting (`1.36%`) vs Extra Trees (`1.05%`)
   - Highlight: Extra Trees achieves lower false alarm rates, minimizing user disruption.

---

### PAGE 4 – Live Message Intelligence & Prediction Audit
**Objective**: Operational auditing table for IT security analysts to inspect individual predictions, confidence scores, and false positive discrepancies.

1. **Header Slicers**:
   - Model Selector (`fact_predictions[model_name]`)
   - Predicted Label Slicer (`Spam` / `Legitimate`)
   - Confidence Range Slider (`fact_predictions[confidence_score]` between `0.00` and `1.00`)
   - Discrepancy Toggle: Shows records where `actual_label <> predicted_label`
2. **Main Visual - Detailed Interactive Table**:
   - Columns:
     - `Message ID` (`dim_messages[message_id]`)
     - `Channel` (`dim_messages[message_type]`)
     - `Actual Label` (`dim_messages[actual_label]`)
     - `Predicted Label` (`fact_predictions[predicted_label]`)
     - `Confidence Score` (`fact_predictions[confidence_score]` with conditional formatting bar)
     - `Message Snippet` (Left 120 characters of `message_text`)
     - `Classification Status` (Calculated column: "Correct", "False Positive", "False Negative")
3. **Conditional Formatting**:
   - `Spam`: Soft red background `#FADBD8`
   - `Legitimate`: Soft green background `#D4EFDF`
   - `False Positive`: Bold red alert text with warning icon

---

## 3. Data Refresh & Maintenance

When new predictions are logged or bulk CSV runs are performed in Streamlit, simply click **Refresh** in Power BI Desktop or trigger the scheduled gateway refresh on Power BI Service. The visual layer dynamically updates to reflect incoming message telemetry.
