-- ==============================================================================
-- SmartShield Advanced SQL Analytics
-- CTEs, Window Functions, Ranking, Period-over-Period LAG, Model Comparisons
-- ==============================================================================

-- 1. Month-Over-Month Spam Growth & Velocity Analysis (LAG & Window Function)
WITH monthly_metrics AS (
    SELECT 
        TO_CHAR(created_at, 'YYYY-MM') AS month_year,
        COUNT(*) AS total_messages,
        SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS spam_count
    FROM messages
    GROUP BY TO_CHAR(created_at, 'YYYY-MM')
),
trend_lagged AS (
    SELECT 
        month_year,
        total_messages,
        spam_count,
        LAG(spam_count, 1) OVER (ORDER BY month_year) AS previous_month_spam,
        ROUND(spam_count * 100.0 / total_messages, 2) AS current_spam_rate
    FROM monthly_metrics
)
SELECT 
    month_year,
    total_messages,
    spam_count,
    COALESCE(previous_month_spam, spam_count) AS previous_month_spam,
    CASE 
        WHEN previous_month_spam IS NULL OR previous_month_spam = 0 THEN 0.0
        ELSE ROUND(((spam_count - previous_month_spam) * 100.0 / previous_month_spam), 2)
    END AS mom_spam_growth_pct,
    current_spam_rate
FROM trend_lagged
ORDER BY month_year;

-- 2. Ranking Highest-Confidence Fraudulent Threats (ROW_NUMBER & DENSE_RANK)
WITH ranked_threats AS (
    SELECT 
        p.prediction_id,
        m.message_type,
        m.actual_label,
        p.model_name,
        p.confidence_score,
        SUBSTRING(m.message_text FROM 1 FOR 80) AS message_preview,
        ROW_NUMBER() OVER (
            PARTITION BY m.message_type 
            ORDER BY p.confidence_score DESC, p.prediction_id ASC
        ) AS rank_within_channel
    FROM predictions p
    JOIN messages m ON p.message_id = m.message_id
    WHERE p.predicted_label = 'Spam'
)
SELECT 
    rank_within_channel,
    message_type,
    model_name,
    confidence_score,
    actual_label,
    message_preview
FROM ranked_threats
WHERE rank_within_channel <= 5
ORDER BY message_type, rank_within_channel;

-- 3. In-Depth False Positive & False Negative Discrepancy Matrix
WITH error_matrix AS (
    SELECT 
        p.model_name,
        m.message_type,
        COUNT(*) AS total_evaluated,
        SUM(CASE WHEN m.actual_label = 'Legitimate' AND p.predicted_label = 'Legitimate' THEN 1 ELSE 0 END) AS true_negatives,
        SUM(CASE WHEN m.actual_label = 'Legitimate' AND p.predicted_label = 'Spam' THEN 1 ELSE 0 END) AS false_positives,
        SUM(CASE WHEN m.actual_label = 'Spam' AND p.predicted_label = 'Legitimate' THEN 1 ELSE 0 END) AS false_negatives,
        SUM(CASE WHEN m.actual_label = 'Spam' AND p.predicted_label = 'Spam' THEN 1 ELSE 0 END) AS true_positives
    FROM predictions p
    JOIN messages m ON p.message_id = m.message_id
    GROUP BY p.model_name, m.message_type
)
SELECT 
    model_name,
    message_type,
    total_evaluated,
    false_positives,
    false_negatives,
    ROUND(false_positives * 100.0 / NULLIF(false_positives + true_negatives, 0), 4) AS false_positive_rate_pct,
    ROUND(false_negatives * 100.0 / NULLIF(false_negatives + true_positives, 0), 4) AS false_negative_rate_pct,
    ROUND((true_positives + true_negatives) * 100.0 / total_evaluated, 2) AS empirical_accuracy_pct
FROM error_matrix
ORDER BY model_name, message_type;

-- 4. Side-by-Side Model Consensus and Disagreement Analysis
WITH paired_predictions AS (
    SELECT 
        p1.message_id,
        m.message_type,
        m.actual_label,
        p1.predicted_label AS voting_prediction,
        p1.confidence_score AS voting_confidence,
        p2.predicted_label AS extra_trees_prediction,
        p2.confidence_score AS extra_trees_confidence
    FROM predictions p1
    JOIN predictions p2 ON p1.message_id = p2.message_id AND p2.model_name = 'Extra Trees Classifier'
    JOIN messages m ON p1.message_id = m.message_id
    WHERE p1.model_name = 'Voting Classifier'
)
SELECT 
    CASE 
        WHEN voting_prediction = extra_trees_prediction THEN 'Consensus Agreement'
        ELSE 'Model Disagreement'
    END AS prediction_consensus,
    COUNT(*) AS message_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS percentage_of_evaluated,
    SUM(CASE WHEN voting_prediction = actual_label THEN 1 ELSE 0 END) AS voting_correct,
    SUM(CASE WHEN extra_trees_prediction = actual_label THEN 1 ELSE 0 END) AS extra_trees_correct
FROM paired_predictions
GROUP BY CASE WHEN voting_prediction = extra_trees_prediction THEN 'Consensus Agreement' ELSE 'Model Disagreement' END;
