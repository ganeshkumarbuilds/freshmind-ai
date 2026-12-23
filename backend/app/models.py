from datetime import date, datetime

from sqlalchemy import (
    REAL,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(16), server_default="planner")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (
        CheckConstraint("role IN ('planner','admin')", name="ck_user_role"),
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    revoked: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))


class Store(Base):
    __tablename__ = "stores"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    city_id: Mapped[int] = mapped_column(index=True)


class Category(Base):
    __tablename__ = "categories"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    parent_id: Mapped[str | None] = mapped_column(
        ForeignKey("categories.id"), index=True
    )
    level: Mapped[int]
    source_code: Mapped[int]
    __table_args__ = (
        CheckConstraint("level BETWEEN 0 AND 3", name="ck_category_level"),
    )


class Product(Base):
    __tablename__ = "products"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    category_id: Mapped[str] = mapped_column(ForeignKey("categories.id"), index=True)
    first_category_id: Mapped[int] = mapped_column(index=True)


class Series(Base):
    __tablename__ = "series"
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id"), primary_key=True, index=True
    )


class Publication(Base):
    __tablename__ = "publications"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_revision: Mapped[str] = mapped_column(String(40))
    forecast_date: Mapped[date] = mapped_column(Date)
    calibration_version: Mapped[str] = mapped_column(String(64))
    provenance: Mapped[dict] = mapped_column(JSONB)
    active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (
        Index(
            "uq_active_publication",
            "active",
            unique=True,
            postgresql_where=text("active"),
        ),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    code: Mapped[str] = mapped_column(String(16), index=True)
    training_cutoff: Mapped[date] = mapped_column(Date)
    feature_schema: Mapped[str] = mapped_column(String(32))


class Forecast(Base):
    __tablename__ = "forecasts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    publication_id: Mapped[str] = mapped_column(
        ForeignKey("publications.id"), index=True
    )
    model_version: Mapped[str] = mapped_column(
        ForeignKey("model_versions.id"), index=True
    )
    model: Mapped[str] = mapped_column(String(16), index=True)
    store_id: Mapped[int]
    product_id: Mapped[int]
    forecast_date: Mapped[date] = mapped_column(Date)
    history_cutoff: Mapped[date] = mapped_column(Date)
    prediction: Mapped[float] = mapped_column(Float)
    uncertainty: Mapped[dict] = mapped_column(JSONB)
    __table_args__ = (
        ForeignKeyConstraint(
            ["store_id", "product_id"], ["series.store_id", "series.product_id"]
        ),
        UniqueConstraint(
            "publication_id",
            "model_version",
            "store_id",
            "product_id",
            "forecast_date",
            name="uq_forecast_key",
        ),
        CheckConstraint(
            "prediction >= 0 AND prediction < 'Infinity'::float8",
            name="ck_forecast_prediction",
        ),
        CheckConstraint("history_cutoff < forecast_date", name="ck_forecast_cutoff"),
        Index(
            "ix_forecast_catalog", "publication_id", "store_id", "product_id", "model"
        ),
    )


class RecommendationSummary(Base):
    __tablename__ = "recommendation_summaries"
    forecast_id: Mapped[str] = mapped_column(
        ForeignKey("forecasts.id"), primary_key=True
    )
    order_quantity: Mapped[float] = mapped_column(Float)
    shortage_probability: Mapped[float] = mapped_column(Float)
    payload: Mapped[dict] = mapped_column(JSONB)
    __table_args__ = (
        CheckConstraint(
            "order_quantity >= 0 AND order_quantity < 'Infinity'::float8",
            name="ck_order_quantity",
        ),
        CheckConstraint(
            "shortage_probability BETWEEN 0 AND 1", name="ck_shortage_probability"
        ),
    )


class ExplanationSummary(Base):
    __tablename__ = "explanation_summaries"
    forecast_id: Mapped[str] = mapped_column(
        ForeignKey("forecasts.id"), primary_key=True
    )
    payload: Mapped[dict] = mapped_column(JSONB)


class SavedScenario(Base):
    __tablename__ = "saved_scenarios"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    forecast_id: Mapped[str] = mapped_column(ForeignKey("forecasts.id"))
    name: Mapped[str] = mapped_column(String(120))
    inputs: Mapped[dict] = mapped_column(JSONB)
    result: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    modified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), index=True)
    action: Mapped[str] = mapped_column(String(48))
    reference: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class KnowledgePublication(Base):
    __tablename__ = "knowledge_publications"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    active: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    embedding_version: Mapped[str] = mapped_column(String(200))
    metadata_json: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    __table_args__ = (
        Index(
            "uq_knowledge_active",
            "active",
            unique=True,
            postgresql_where=text("active"),
        ),
    )


class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    publication_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_publications.id"), index=True
    )
    source: Mapped[str] = mapped_column(String(240))
    title: Mapped[str] = mapped_column(String(200))
    fingerprint: Mapped[str] = mapped_column(String(64))
    scope: Mapped[str] = mapped_column(String(160))
    __table_args__ = (UniqueConstraint("publication_id", "source"),)


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_documents.id"), index=True
    )
    heading: Mapped[str] = mapped_column(Text)
    position: Mapped[int] = mapped_column()
    content: Mapped[str] = mapped_column(Text)
    fingerprint: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[list[float] | None] = mapped_column(ARRAY(REAL))
    __table_args__ = (UniqueConstraint("document_id", "position"),)


class Conversation(Base):
    __tablename__ = "copilot_conversations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ConversationTurn(Base):
    __tablename__ = "copilot_turns"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("copilot_conversations.id", ondelete="CASCADE"), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    response: Mapped[dict] = mapped_column(JSONB)
    elapsed_ms: Mapped[int] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
