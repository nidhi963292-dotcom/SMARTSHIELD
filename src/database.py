"""
SmartShield - Database & Storage Layer
Provides robust, parameterized access to PostgreSQL with automatic SQLite fallback.
Handles schema initialization, data seeding, live predictions logging,
analytical aggregations, and Power BI CSV dataset exports.
"""

import os
import sys
import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd
from sqlalchemy import (
    create_engine,
    text,
    MetaData,
    Table,
    Column,
    String,
    Text,
    Integer,
    Numeric,
    DateTime,
    BigInteger,
    ForeignKey,
    CheckConstraint
)
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Load environment variables
load_dotenv(os.path.join(BASE_DIR, ".env"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "smartshield_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DATABASE_URL = os.getenv("DATABASE_URL")

SQLITE_PATH = os.path.join(BASE_DIR, "data", "smartshield.db")
SQLITE_URL = f"sqlite:///{SQLITE_PATH}"


def get_db_engine():
    """
    Attempts to connect to PostgreSQL.
    If PostgreSQL is unreachable or credentials are unconfigured,
    smoothly falls back to local SQLite to ensure zero-friction operation.
    """
    pg_url = DATABASE_URL
    if not pg_url and DB_USER and DB_PASSWORD and DB_HOST and DB_NAME:
        pg_url = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

    if pg_url:
        try:
            engine = create_engine(pg_url, pool_pre_ping=True, connect_args={"connect_timeout": 3})
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logging.info("Connected to PostgreSQL database at %s:%s/%s", DB_HOST, DB_PORT, DB_NAME)
            return engine
        except Exception as e:
            logging.warning("Could not connect to PostgreSQL (%s). Falling back to SQLite at %s", e, SQLITE_PATH)

    # SQLite fallback
    os.makedirs(os.path.dirname(SQLITE_PATH), exist_ok=True)
    engine = create_engine(SQLITE_URL)
    logging.info("Using SQLite database at %s", SQLITE_PATH)
    return engine


ENGINE = get_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=ENGINE)
Base = declarative_base()


class MessageRecord(Base):
    __tablename__ = "messages"

    message_id = Column(String(64), primary_key=True)
    message_text = Column(Text, nullable=False)
    message_type = Column(String(20), nullable=False)
    actual_label = Column(String(20), nullable=False)
    char_count = Column(Integer)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class PredictionRecord(Base):
    __tablename__ = "predictions"

    prediction_id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    message_id = Column(String(64), ForeignKey("messages.message_id", ondelete="CASCADE"), nullable=True)
    model_name = Column(String(64), nullable=False)
    predicted_label = Column(String(20), nullable=False)
    confidence_score = Column(Numeric(5, 4), nullable=False)
    predicted_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ModelEvaluationRecord(Base):
    __tablename__ = "model_evaluations"

    evaluation_id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    model_name = Column(String(64), nullable=False)
    accuracy = Column(Numeric(6, 4), nullable=False)
    precision = Column(Numeric(6, 4), nullable=False)
    recall = Column(Numeric(6, 4), nullable=False)
    f1_score = Column(Numeric(6, 4), nullable=False)
    false_positive_count = Column(Integer, nullable=False)
    false_negative_count = Column(Integer, nullable=False)
    false_positive_rate = Column(Numeric(6, 4))
    false_negative_rate = Column(Numeric(6, 4))
    evaluation_date = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def init_db():
    """Creates database schema if not already initialized."""
    Base.metadata.create_all(bind=ENGINE)
    logging.info("Database tables verified/created successfully.")


def seed_database(limit: int = 3000):
    """
    Populates database with clean benchmark records, predictions from both models,
    and historical evaluation benchmarks via batch processing.
    """
    init_db()
    from src.prediction import get_detector
    from src.preprocessing import preprocess_text

    clean_path = os.path.join(BASE_DIR, "data", "processed", "cleaned_spam_dataset.csv")
    eval_path = os.path.join(BASE_DIR, "reports", "evaluation_metrics.csv")

    if not os.path.exists(clean_path):
        logging.warning("Cleaned dataset not found; skipping seed.")
        return

    df = pd.read_csv(clean_path).head(limit)
    detector = get_detector()

    with SessionLocal() as session:
        # Check if already seeded
        msg_count = session.query(MessageRecord).count()
        if msg_count >= len(df):
            logging.info("Database already seeded with %d messages.", msg_count)
            return

        logging.info("Pre-processing and batch classifying %d messages for database seed...", len(df))
        processed_texts = [preprocess_text(t) for t in df["text"]]
        vecs = detector._vectorizer.transform(processed_texts)

        voting_preds = detector._models["voting_classifier"].predict(vecs)
        voting_probs = detector._models["voting_classifier"].predict_proba(vecs)

        extra_preds = detector._models["extra_trees"].predict(vecs)
        extra_probs = detector._models["extra_trees"].predict_proba(vecs)

        messages_to_add = []
        predictions_to_add = []
        now = datetime.now(timezone.utc)

        for i, row in df.reset_index(drop=True).iterrows():
            m_id = str(row["message_id"])
            m_text = str(row["text"])
            m_type = str(row["message_type"])
            m_label = str(row["label"])

            messages_to_add.append(MessageRecord(
                message_id=m_id,
                message_text=m_text,
                message_type=m_type,
                actual_label=m_label,
                char_count=len(m_text),
                created_at=now
            ))

            v_p = voting_preds[i]
            v_conf = float(voting_probs[i][1] if v_p == 1 else voting_probs[i][0])
            predictions_to_add.append(PredictionRecord(
                message_id=m_id,
                model_name="Voting Classifier",
                predicted_label="Spam" if v_p == 1 else "Legitimate",
                confidence_score=round(v_conf, 4),
                predicted_at=now
            ))

            e_p = extra_preds[i]
            e_conf = float(extra_probs[i][1] if e_p == 1 else extra_probs[i][0])
            predictions_to_add.append(PredictionRecord(
                message_id=m_id,
                model_name="Extra Trees Classifier",
                predicted_label="Spam" if e_p == 1 else "Legitimate",
                confidence_score=round(e_conf, 4),
                predicted_at=now
            ))

        session.bulk_save_objects(messages_to_add)
        session.bulk_save_objects(predictions_to_add)

        # Seed model evaluations if present
        if os.path.exists(eval_path):
            eval_df = pd.read_csv(eval_path)
            for _, erow in eval_df.iterrows():
                eval_rec = ModelEvaluationRecord(
                    model_name=str(erow["model_name"]),
                    accuracy=float(erow["accuracy"]),
                    precision=float(erow["precision"]),
                    recall=float(erow["recall"]),
                    f1_score=float(erow["f1_score"]),
                    false_positive_count=int(erow["false_positives"]),
                    false_negative_count=int(erow["false_negatives"]),
                    false_positive_rate=float(erow["false_positive_rate"]),
                    false_negative_rate=float(erow["false_negative_rate"]),
                    evaluation_date=now
                )
                session.add(eval_rec)

        session.commit()
        logging.info("Successfully seeded %d messages and %d predictions.", len(messages_to_add), len(predictions_to_add))


def log_live_prediction(text_msg: str, message_type: str, model_name: str,
                         predicted_label: str, confidence_score: float,
                         actual_label: Optional[str] = None) -> int:
    """Logs a single user prediction into database when requested."""
    init_db()
    with SessionLocal() as session:
        m_id = f"LIVE_{int(datetime.now().timestamp() * 1000)}"
        msg = MessageRecord(
            message_id=m_id,
            message_text=text_msg,
            message_type=message_type,
            actual_label=actual_label if actual_label else "Unlabeled",
            char_count=len(text_msg),
            created_at=datetime.now(timezone.utc)
        )
        session.add(msg)

        pred = PredictionRecord(
            message_id=m_id,
            model_name=model_name,
            predicted_label=predicted_label,
            confidence_score=round(confidence_score, 4),
            predicted_at=datetime.now(timezone.utc)
        )
        session.add(pred)
        session.commit()
        return pred.prediction_id


def get_prediction_history(limit: int = 100, message_type: Optional[str] = None,
                           predicted_label: Optional[str] = None,
                           model_name: Optional[str] = None) -> pd.DataFrame:
    """Retrieves prediction history with joined message details and filtering."""
    init_db()
    query = """
    SELECT 
        p.prediction_id,
        p.predicted_at,
        p.model_name,
        p.predicted_label,
        p.confidence_score,
        m.message_type,
        m.actual_label,
        m.char_count,
        m.message_text
    FROM predictions p
    JOIN messages m ON p.message_id = m.message_id
    WHERE 1=1
    """
    params = {}
    if message_type and message_type != "All":
        query += " AND m.message_type = :mtype"
        params["mtype"] = message_type
    if predicted_label and predicted_label != "All":
        query += " AND p.predicted_label = :plabel"
        params["plabel"] = predicted_label
    if model_name and model_name != "All":
        query += " AND p.model_name = :mname"
        params["mname"] = model_name

    query += " ORDER BY p.predicted_at DESC LIMIT :lim"
    params["lim"] = limit

    with ENGINE.connect() as conn:
        df = pd.read_sql(text(query), conn, params=params)
    return df


def get_kpi_summary() -> Dict[str, Any]:
    """Computes headline KPIs for Streamlit dashboard and executive reporting."""
    init_db()
    with ENGINE.connect() as conn:
        total_msg = conn.execute(text("SELECT COUNT(*) FROM messages")).scalar() or 0
        total_spam = conn.execute(text("SELECT COUNT(*) FROM messages WHERE actual_label = 'Spam'")).scalar() or 0
        total_legit = conn.execute(text("SELECT COUNT(*) FROM messages WHERE actual_label = 'Legitimate'")).scalar() or 0
        sms_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE message_type = 'SMS'")).scalar() or 0
        email_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE message_type = 'Email'")).scalar() or 0
        total_preds = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar() or 0

    spam_pct = round((total_spam / total_msg * 100), 2) if total_msg > 0 else 0.0
    return {
        "total_messages": total_msg,
        "total_spam": total_spam,
        "total_legitimate": total_legit,
        "spam_percentage": spam_pct,
        "sms_count": sms_count,
        "email_count": email_count,
        "total_predictions": total_preds
    }


def export_powerbi_tables():
    """
    Exports clean relational CSV datasets into data/exports/ for Power BI Desktop ingestion:
    - dim_messages.csv
    - fact_predictions.csv
    - dim_model_evaluations.csv
    """
    export_dir = os.path.join(BASE_DIR, "data", "exports")
    os.makedirs(export_dir, exist_ok=True)

    with ENGINE.connect() as conn:
        df_msg = pd.read_sql(text("SELECT * FROM messages"), conn)
        df_pred = pd.read_sql(text("SELECT * FROM predictions"), conn)
        df_eval = pd.read_sql(text("SELECT * FROM model_evaluations"), conn)

    df_msg.to_csv(os.path.join(export_dir, "dim_messages.csv"), index=False)
    df_pred.to_csv(os.path.join(export_dir, "fact_predictions.csv"), index=False)
    df_eval.to_csv(os.path.join(export_dir, "dim_model_evaluations.csv"), index=False)
    logging.info("Exported Power BI datasets -> %s", export_dir)


if __name__ == "__main__":
    init_db()
    seed_database(limit=2500)
    export_powerbi_tables()
