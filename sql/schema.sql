-- ==============================================================================
-- SmartShield Database Schema (PostgreSQL)
-- Multi-Model SMS & Email Spam Detection and Analytics Platform
-- Normalized Relational Schema with Foreign Keys, Constraints, and Indexes
-- ==============================================================================

-- Drop tables in reverse dependency order if recreating
DROP TABLE IF EXISTS predictions CASCADE;
DROP TABLE IF EXISTS model_evaluations CASCADE;
DROP TABLE IF EXISTS messages CASCADE;

-- ------------------------------------------------------------------------------
-- 1. MESSAGES TABLE
-- Stores raw and ingested SMS/Email communications with ground truth labels
-- ------------------------------------------------------------------------------
CREATE TABLE messages (
    message_id VARCHAR(64) PRIMARY KEY,
    message_text TEXT NOT NULL,
    message_type VARCHAR(20) NOT NULL CHECK (message_type IN ('SMS', 'Email')),
    actual_label VARCHAR(20) NOT NULL CHECK (actual_label IN ('Spam', 'Legitimate')),
    char_count INTEGER GENERATED ALWAYS AS (LENGTH(message_text)) STORED,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes on messages for analytical query acceleration
CREATE INDEX idx_messages_type ON messages(message_type);
CREATE INDEX idx_messages_label ON messages(actual_label);
CREATE INDEX idx_messages_created_at ON messages(created_at);
CREATE INDEX idx_messages_type_label ON messages(message_type, actual_label);

-- ------------------------------------------------------------------------------
-- 2. PREDICTIONS TABLE
-- Stores historical predictions from both ML models with confidence scores
-- ------------------------------------------------------------------------------
CREATE TABLE predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    message_id VARCHAR(64) REFERENCES messages(message_id) ON DELETE CASCADE,
    model_name VARCHAR(64) NOT NULL,
    predicted_label VARCHAR(20) NOT NULL CHECK (predicted_label IN ('Spam', 'Legitimate')),
    confidence_score NUMERIC(5, 4) NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    predicted_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for prediction queries and join performance
CREATE INDEX idx_predictions_message_id ON predictions(message_id);
CREATE INDEX idx_predictions_model ON predictions(model_name);
CREATE INDEX idx_predictions_label ON predictions(predicted_label);
CREATE INDEX idx_predictions_model_label ON predictions(model_name, predicted_label);
CREATE INDEX idx_predictions_predicted_at ON predictions(predicted_at);

-- ------------------------------------------------------------------------------
-- 3. MODEL EVALUATIONS TABLE
-- Tracks versioned model validation benchmarks and performance metrics
-- ------------------------------------------------------------------------------
CREATE TABLE model_evaluations (
    evaluation_id BIGSERIAL PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    accuracy NUMERIC(6, 4) NOT NULL,
    precision NUMERIC(6, 4) NOT NULL,
    recall NUMERIC(6, 4) NOT NULL,
    f1_score NUMERIC(6, 4) NOT NULL,
    false_positive_count INTEGER NOT NULL,
    false_negative_count INTEGER NOT NULL,
    false_positive_rate NUMERIC(6, 4),
    false_negative_rate NUMERIC(6, 4),
    evaluation_date TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_evaluations_model ON model_evaluations(model_name);
CREATE INDEX idx_evaluations_date ON model_evaluations(evaluation_date);
