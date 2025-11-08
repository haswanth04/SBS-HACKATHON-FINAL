from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Text, Float, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os

load_dotenv()

DB_URL = os.getenv("DB_URL", "sqlite:///trustguard.db")

connect_args = {}
if DB_URL.startswith("sqlite"):
    connect_args = {
        "check_same_thread": False
    }

engine = create_engine(DB_URL, echo=False, connect_args=connect_args)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(200), unique=True, index=True)
    password_hash = Column(String(255))
    auth_provider = Column(String(50), default="local")
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)
    
    # Relationships
    processed_reviews = relationship("ProcessedReview", back_populates="user", cascade="all, delete-orphan")
    feedbacks = relationship("Feedback", back_populates="user", cascade="all, delete-orphan")

class ProcessedReview(Base):
    __tablename__ = "processed_reviews"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    review_id = Column(String(255), index=True, nullable=False)
    text = Column(Text, nullable=False)
    fake_prob = Column(Float, nullable=False)
    label = Column(String(20), nullable=False)  # 'fake' or 'genuine'
    action = Column(String(50), nullable=True)  # 'AutoFlag', 'Escalate', 'Downrank', 'Pass'
    signals = Column(JSON, nullable=True)  # Store ml, text, burst, sim scores
    threshold = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = relationship("User", back_populates="processed_reviews")
    explanations = relationship("Explanation", back_populates="review", cascade="all, delete-orphan", foreign_keys="[Explanation.processed_review_id]")
    feedbacks = relationship("Feedback", back_populates="review", cascade="all, delete-orphan", foreign_keys="[Feedback.processed_review_id]")

class Explanation(Base):
    __tablename__ = "explanations"
    id = Column(Integer, primary_key=True, autoincrement=True)
    processed_review_id = Column(Integer, ForeignKey("processed_reviews.id"), nullable=False, index=True)
    review_id = Column(String(255), index=True, nullable=False)  # Keep for easy lookup
    explanation_text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    review = relationship("ProcessedReview", back_populates="explanations", foreign_keys=[processed_review_id])

class Feedback(Base):
    __tablename__ = "feedbacks"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    processed_review_id = Column(Integer, ForeignKey("processed_reviews.id"), nullable=False, index=True)
    review_id = Column(String(255), index=True, nullable=False)  # Keep for easy lookup
    model_prediction = Column(String(20), nullable=False)  # What the model predicted
    correct_label = Column(String(20), nullable=False)  # What user says is correct
    fake_prob = Column(Float, nullable=False)
    threshold_before = Column(Float, nullable=True)
    threshold_after = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = relationship("User", back_populates="feedbacks")
    review = relationship("ProcessedReview", back_populates="feedbacks", foreign_keys=[processed_review_id])

class SystemThreshold(Base):
    __tablename__ = "system_thresholds"
    id = Column(Integer, primary_key=True, autoincrement=True)
    threshold_value = Column(Float, nullable=False)
    updated_by_user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow)
    reason = Column(String(500), nullable=True)  # Why threshold was changed

def init_db():
    """Initialize database and add missing columns if needed"""
    # Create all tables
    Base.metadata.create_all(engine)
    
    # Add missing columns to existing tables (migration)
    from sqlalchemy import text, inspect
    
    inspector = inspect(engine)
    if 'users' in inspector.get_table_names():
        columns = [col['name'] for col in inspector.get_columns('users')]
        if 'last_login' not in columns:
            try:
                with engine.begin() as conn:  # begin() auto-commits
                    conn.execute(text("ALTER TABLE users ADD COLUMN last_login DATETIME"))
                print("✓ Added last_login column to users table")
            except Exception as e:
                # Column might already exist or other error
                print(f"Note: Could not add last_login column: {e}")
