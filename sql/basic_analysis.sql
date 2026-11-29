-- ==============================================================================
-- SmartShield Basic SQL Analytics
-- foundational queries for volume, class balance, and message distributions
-- ==============================================================================

-- 1. Total Number of Ingested Messages
SELECT 
    COUNT(*) AS total_messages
FROM messages;

-- 2. Spam vs. Legitimate Counts and Proportions
SELECT 
    actual_label,
    COUNT(*) AS message_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS percentage_share
FROM messages
GROUP BY actual_label
ORDER BY message_count DESC;

-- 3. Overall Spam Percentage
SELECT 
    COUNT(*) AS total_messages,
    SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS total_spam,
    ROUND(SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS spam_percentage
FROM messages;

-- 4. Message Type Distribution (SMS vs Email)
SELECT 
    message_type,
    COUNT(*) AS total_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS percentage_of_total
FROM messages
GROUP BY message_type
ORDER BY total_count DESC;

-- 5. Daily Ingestion Volume
SELECT 
    DATE(created_at) AS ingestion_date,
    COUNT(*) AS daily_message_count,
    SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS daily_spam_count
FROM messages
GROUP BY DATE(created_at)
ORDER BY ingestion_date DESC;

-- 6. Monthly Spam and Legitimate Volume
SELECT 
    TO_CHAR(created_at, 'YYYY-MM') AS month_year,
    COUNT(*) AS total_volume,
    SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) AS spam_volume,
    SUM(CASE WHEN actual_label = 'Legitimate' THEN 1 ELSE 0 END) AS legitimate_volume,
    ROUND(SUM(CASE WHEN actual_label = 'Spam' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS monthly_spam_rate
FROM messages
GROUP BY TO_CHAR(created_at, 'YYYY-MM')
ORDER BY month_year ASC;
