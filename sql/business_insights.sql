-- ==============================================================================
-- SmartShield Business Insights & Strategic Decision Queries
-- Answers executive and operational inquiries on security posture and system performance
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- INSIGHT 1: Channel Risk Vulnerability (SMS Smishing vs. Email Phishing)
-- Business Question: Where should fraud operations concentrate filtering resources?
-- ------------------------------------------------------------------------------
SELECT 
    message_type AS communication_channel,
    COUNT(*) AS total_traffic,
    SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS fraudulent_traffic,
    ROUND(SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS spam_incident_rate,
    ROUND(AVG(LENGTH(message_text)), 0) AS avg_message_length_chars
FROM messages
GROUP BY message_type;

-- ------------------------------------------------------------------------------
-- INSIGHT 2: Critical False Positive Impact Analysis (User Experience Protection)
-- Business Question: What is the risk of blocking legitimate critical business messages?
-- ------------------------------------------------------------------------------
SELECT 
    p.model_name,
    COUNT(CASE WHEN m.actual_label = 'Legitimate' AND p.predicted_label = 'Spam' THEN 1 END) AS false_alarms_count,
    ROUND(
        COUNT(CASE WHEN m.actual_label = 'Legitimate' AND p.predicted_label = 'Spam' THEN 1 END) * 100.0 / 
        NULLIF(COUNT(CASE WHEN m.actual_label = 'Legitimate' THEN 1 END), 0),
        4
    ) AS false_positive_percentage,
    ROUND(AVG(CASE WHEN m.actual_label = 'Legitimate' AND p.predicted_label = 'Spam' THEN p.confidence_score END), 4) AS avg_fp_confidence
FROM predictions p
JOIN messages m ON p.message_id = m.message_id
GROUP BY p.model_name;

-- ------------------------------------------------------------------------------
-- INSIGHT 3: High-Confidence Threat Triage
-- Business Question: Which threats can be auto-quarantined (>90% confidence)?
-- ------------------------------------------------------------------------------
SELECT 
    p.model_name,
    p.predicted_label,
    COUNT(CASE WHEN p.confidence_score >= 0.90 THEN 1 END) AS high_confidence_volume,
    COUNT(CASE WHEN p.confidence_score >= 0.70 AND p.confidence_score < 0.90 THEN 1 END) AS moderate_confidence_volume,
    COUNT(CASE WHEN p.confidence_score < 0.70 THEN 1 END) AS low_confidence_manual_review_needed
FROM predictions p
WHERE p.predicted_label = 'Spam'
GROUP BY p.model_name, p.predicted_label;

-- ------------------------------------------------------------------------------
-- INSIGHT 4: Message Verbosity vs. Malicious Intent
-- Business Question: Do spammers compose shorter or longer messages across formats?
-- ------------------------------------------------------------------------------
SELECT 
    message_type,
    CASE 
        WHEN LENGTH(message_text) < 100 THEN '1. Micro (<100 chars)'
        WHEN LENGTH(message_text) BETWEEN 100 AND 300 THEN '2. Short (100-300 chars)'
        WHEN LENGTH(message_text) BETWEEN 301 AND 1000 THEN '3. Medium (301-1000 chars)'
        ELSE '4. Long (>1000 chars)'
    END AS verbosity_tier,
    COUNT(*) AS total_messages,
    SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS spam_count,
    ROUND(SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS spam_rate_pct
FROM messages
GROUP BY message_type, 
    CASE 
        WHEN LENGTH(message_text) < 100 THEN '1. Micro (<100 chars)'
        WHEN LENGTH(message_text) BETWEEN 100 AND 300 THEN '2. Short (100-300 chars)'
        WHEN LENGTH(message_text) BETWEEN 301 AND 1000 THEN '3. Medium (301-1000 chars)'
        ELSE '4. Long (>1000 chars)'
    END
ORDER BY message_type, verbosity_tier;
