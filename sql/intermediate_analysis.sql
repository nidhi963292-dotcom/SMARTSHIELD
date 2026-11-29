-- ==============================================================================
-- SmartShield Intermediate SQL Analytics
-- Cross-tabulations, trend patterns, length correlations, and model metrics
-- ==============================================================================

-- 1. Spam Percentage by Channel / Message Type (SMS vs Email Risk Exposure)
SELECT 
    message_type,
    COUNT(*) AS total_messages,
    SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS spam_count,
    SUM(CASE WHEN actual_label = 'Legitimate' THEN 1 ELSE 0 END) AS legitimate_count,
    ROUND(SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS spam_rate_percentage
FROM messages
GROUP BY message_type
ORDER BY spam_rate_percentage DESC;

-- 2. Message Length vs. Spam Classification
-- Analyzes character lengths across SMS and Email to detect structural differences
SELECT 
    message_type,
    actual_label,
    COUNT(*) AS sample_size,
    ROUND(AVG(LENGTH(message_text)), 1) AS avg_char_length,
    MIN(LENGTH(message_text)) AS min_char_length,
    MAX(LENGTH(message_text)) AS max_char_length
FROM messages
GROUP BY message_type, actual_label
ORDER BY message_type, actual_label;

-- 3. Top High-Risk Spam Keywords Identified via Text Filtering
SELECT 
    keyword,
    COUNT(*) AS occurrence_count,
    ROUND(AVG(CASE WHEN m.actual_label = 'Spam' THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS spam_correlation_pct
FROM (
    SELECT 'free' AS keyword UNION ALL
    SELECT 'winner' UNION ALL
    SELECT 'prize' UNION ALL
    SELECT 'urgent' UNION ALL
    SELECT 'claim' UNION ALL
    SELECT 'call' UNION ALL
    SELECT 'cash' UNION ALL
    SELECT 'guaranteed' UNION ALL
    SELECT 'account' UNION ALL
    SELECT 'security'
) k
JOIN messages m ON LOWER(m.message_text) LIKE '%' || k.keyword || '%'
GROUP BY keyword
ORDER BY spam_correlation_pct DESC, occurrence_count DESC;

-- 4. Duplicate Message Detection & Frequency Analysis
SELECT 
    message_type,
    message_text,
    actual_label,
    COUNT(*) AS duplicate_occurrences
FROM messages
GROUP BY message_type, message_text, actual_label
HAVING COUNT(*) > 1
ORDER BY duplicate_occurrences DESC
LIMIT 10;

-- 5. Model-wise Prediction Volume and Distribution
SELECT 
    p.model_name,
    p.predicted_label,
    COUNT(*) AS total_predictions,
    ROUND(AVG(p.confidence_score), 4) AS avg_confidence,
    MIN(p.confidence_score) AS min_confidence,
    MAX(p.confidence_score) AS max_confidence
FROM predictions p
GROUP BY p.model_name, p.predicted_label
ORDER BY p.model_name, total_predictions DESC;
