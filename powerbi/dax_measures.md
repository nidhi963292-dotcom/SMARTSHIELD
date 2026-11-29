# SmartShield Power BI DAX Measures Reference Guide

This document catalogs all DAX (Data Analysis Expressions) measures engineered for the **SmartShield Multi-Model Spam Detection & Analytics Platform** Power BI Report.

---

## Data Model Architecture (Star Schema)

- **`dim_messages`**: Message dimension containing `message_id`, `message_text`, `message_type`, `actual_label`, `char_count`, `created_at`.
- **`fact_predictions`**: Fact table capturing model inferences with `prediction_id`, `message_id` (FK), `model_name`, `predicted_label`, `confidence_score`, `predicted_at`.
- **`dim_model_evaluations`**: Model benchmark evaluation metrics (`model_name`, `accuracy`, `precision`, `recall`, `f1_score`, `false_positive_count`, `false_negative_count`, `false_positive_rate`, `false_negative_rate`).

**Relationship**:
- `dim_messages[message_id]` `1 <--- *` `fact_predictions[message_id]` (One-to-Many, Single Cross-Filter).

---

## 1. Volume & Baseline KPI Measures

### Total Messages Analysed
```dax
Total Messages Analysed = COUNTROWS('dim_messages')
```
*Purpose*: Displays the total volume of communications ingested and audited.

### Total Spam Messages
```dax
Total Spam Messages = 
CALCULATE(
    COUNTROWS('dim_messages'),
    'dim_messages'[actual_label] = "Spam"
)
```
*Purpose*: Counts verified malicious/fraudulent messages in the corpus.

### Total Legitimate Messages
```dax
Total Legitimate Messages = 
CALCULATE(
    COUNTROWS('dim_messages'),
    'dim_messages'[actual_label] = "Legitimate"
)
```
*Purpose*: Counts valid business/personal communications.

### Spam Percentage
```dax
Spam Percentage = 
DIVIDE([Total Spam Messages], [Total Messages Analysed], 0)
```
*Format*: Percentage (`0.0%`).
*Purpose*: Establishes global attack saturation across all incoming channels.

### SMS Traffic Volume
```dax
SMS Count = 
CALCULATE(
    COUNTROWS('dim_messages'),
    'dim_messages'[message_type] = "SMS"
)
```

### Email Traffic Volume
```dax
Email Count = 
CALCULATE(
    COUNTROWS('dim_messages'),
    'dim_messages'[message_type] = "Email"
)
```

---

## 2. Channel Risk & Ratio Measures

### SMS Spam Rate
```dax
SMS Spam Rate = 
DIVIDE(
    CALCULATE(COUNTROWS('dim_messages'), 'dim_messages'[message_type] = "SMS", 'dim_messages'[actual_label] = "Spam"),
    [SMS Count],
    0
)
```

### Email Spam Rate
```dax
Email Spam Rate = 
DIVIDE(
    CALCULATE(COUNTROWS('dim_messages'), 'dim_messages'[message_type] = "Email", 'dim_messages'[actual_label] = "Spam"),
    [Email Count],
    0
)
```

### Average Message Length (Characters)
```dax
Avg Message Length Chars = AVERAGE('dim_messages'[char_count])
```

---

## 3. Model Performance & Discrepancy Measures

### Prediction Accuracy
```dax
Model Accuracy = 
DIVIDE(
    CALCULATE(
        COUNTROWS('fact_predictions'),
        USERELATIONSHIP('fact_predictions'[message_id], 'dim_messages'[message_id]),
        'fact_predictions'[predicted_label] = RELATED('dim_messages'[actual_label])
    ),
    COUNTROWS('fact_predictions'),
    0
)
```

### True Positives (TP)
```dax
True Positives = 
CALCULATE(
    COUNTROWS('fact_predictions'),
    'fact_predictions'[predicted_label] = "Spam",
    RELATED('dim_messages'[actual_label]) = "Spam"
)
```

### True Negatives (TN)
```dax
True Negatives = 
CALCULATE(
    COUNTROWS('fact_predictions'),
    'fact_predictions'[predicted_label] = "Legitimate",
    RELATED('dim_messages'[actual_label]) = "Legitimate"
)
```

### False Positives (FP - False Alarms)
```dax
False Positives = 
CALCULATE(
    COUNTROWS('fact_predictions'),
    'fact_predictions'[predicted_label] = "Spam",
    RELATED('dim_messages'[actual_label]) = "Legitimate"
)
```
*Business Importance*: Critical UX indicator. High false positives cause legitimate communications to be blocked or quarantined.

### False Negatives (FN - Missed Threats)
```dax
False Negatives = 
CALCULATE(
    COUNTROWS('fact_predictions'),
    'fact_predictions'[predicted_label] = "Legitimate",
    RELATED('dim_messages'[actual_label]) = "Spam"
)
```
*Business Importance*: Security breach risk. Measures malicious spam slipping into user inboxes.

### Empirical Precision
```dax
Model Precision = 
DIVIDE([True Positives], [True Positives] + [False Positives], 0)
```

### Empirical Recall (Sensitivity)
```dax
Model Recall = 
DIVIDE([True Positives], [True Positives] + [False Negatives], 0)
```

### F1-Score
```dax
Model F1-Score = 
VAR P = [Model Precision]
VAR R = [Model Recall]
RETURN
DIVIDE(2 * P * R, P + R, 0)
```

### Average Confidence Score
```dax
Avg Confidence Score = AVERAGE('fact_predictions'[confidence_score])
```

### High-Confidence Quarantined Threats
```dax
High Confidence Threats = 
CALCULATE(
    COUNTROWS('fact_predictions'),
    'fact_predictions'[predicted_label] = "Spam",
    'fact_predictions'[confidence_score] >= 0.90
)
```

---

## 4. Time Intelligence & Trend Measures

### Month-over-Month (MoM) Spam Volume Change
```dax
Spam MoM Change = 
VAR CurrentMonthSpam = [Total Spam Messages]
VAR PrevMonthSpam = 
    CALCULATE(
        [Total Spam Messages],
        DATEADD('dim_messages'[created_at], -1, MONTH)
    )
RETURN
    DIVIDE(CurrentMonthSpam - PrevMonthSpam, PrevMonthSpam, 0)
```
