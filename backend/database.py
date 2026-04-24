# ============================================================
# backend/database.py
# ============================================================
# PostgreSQL connection + table definitions.
#
# Tables:
#   users         — user profiles
#   conversations — chat session metadata
#   messages      — individual messages in each session
#
# WHY SQLAlchemy over raw SQL?
# Type safety, migration support via Alembic, and no
# SQL injection risk. Industry standard for Python backends.
# ============================================================

from sqlalchemy import (
    create_engine, Column, String, Text,
    DateTime, Integer, ForeignKey, Float
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.sql import func
from config import get_settings
import uuid

settings = get_settings()

engine = create_engine(
    settings.postgres_url,
    pool_pre_ping=True,   # reconnect if connection dropped
    pool_size=5,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency — yields a DB session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Models ──────────────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id            = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name          = Column(String, nullable=False)
    created_at    = Column(DateTime(timezone=True), server_default=func.now())
    conversations = relationship("Conversation", back_populates="user")


class Conversation(Base):
    __tablename__ = "conversations"

    id         = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id    = Column(String, ForeignKey("users.id"), nullable=False)
    title      = Column(String, default="New conversation")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    user       = relationship("User", back_populates="conversations")
    messages   = relationship("Message", back_populates="conversation")


class Message(Base):
    __tablename__ = "messages"

    id              = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id = Column(String, ForeignKey("conversations.id"), nullable=False)
    role            = Column(String, nullable=False)   # "user" or "assistant"
    content         = Column(Text, nullable=False)
    confidence      = Column(Float, nullable=True)     # fact-check score 0-1
    sources         = Column(Text, nullable=True)      # JSON list of source citations
    created_at      = Column(DateTime(timezone=True), server_default=func.now())
    conversation    = relationship("Conversation", back_populates="messages")


class Document(Base):
    __tablename__ = "documents"

    id         = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id    = Column(String, ForeignKey("users.id"), nullable=False)
    filename   = Column(String, nullable=False)
    filepath   = Column(String, nullable=False)
    chunk_count= Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


def create_tables():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
