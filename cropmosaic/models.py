"""Database schema. Migrations in migrations/ are the source of truth for DDL."""
import uuid
from datetime import datetime, timezone

from sqlalchemy import (CheckConstraint, DateTime, Float, ForeignKey, Index, String, Text,
                        func)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


def uuid_pk():
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def created():
    return mapped_column(DateTime(timezone=True), default=now, server_default=func.now(),
                         nullable=False)


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = uuid_pk()
    email: Mapped[str] = mapped_column(String(254), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = created()


class AuthSession(Base):
    __tablename__ = "sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    csrf_token: Mapped[str] = mapped_column(String(64), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = created()


class Farm(Base):
    __tablename__ = "farms"
    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    state: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    district: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    created_at: Mapped[datetime] = created()
    updated_at: Mapped[datetime] = created()
    # Soft delete, so saved runs keep pointing at something real.
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    plots: Mapped[list["Plot"]] = relationship(
        cascade="all, delete-orphan", order_by="Plot.position", lazy="selectin")


class Plot(Base):
    __tablename__ = "plots"
    __table_args__ = (CheckConstraint("area_ha > 0", name="ck_plots_area"),)
    id: Mapped[uuid.UUID] = uuid_pk()
    farm_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("farms.id", ondelete="CASCADE"), nullable=False, index=True)
    position: Mapped[int] = mapped_column(nullable=False, default=0)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    area_ha: Mapped[float] = mapped_column(Float, nullable=False)
    irrigation: Mapped[str] = mapped_column(String(20), nullable=False, default="other")
    soil_test: Mapped[dict | None] = mapped_column(JSONB)


class Crop(Base):
    __tablename__ = "crops"
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    season: Mapped[str] = mapped_column(String(10), nullable=False)
    market_product: Mapped[str] = mapped_column(String(100), nullable=False)


class OptimizationRun(Base):
    __tablename__ = "optimization_runs"
    __table_args__ = (Index("ix_runs_user_created", "user_id", "created_at"),)
    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    farm_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("farms.id", ondelete="RESTRICT"), nullable=False, index=True)
    parent_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("optimization_runs.id", ondelete="CASCADE"), index=True)
    farm_name: Mapped[str] = mapped_column(String(100), nullable=False)
    label: Mapped[str | None] = mapped_column(String(100))
    season: Mapped[str] = mapped_column(String(10), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    area_ha: Mapped[float] = mapped_column(Float, nullable=False)
    water_m3: Mapped[float] = mapped_column(Float, nullable=False)
    budget_inr: Mapped[float] = mapped_column(Float, nullable=False)
    best_profit_inr: Mapped[float] = mapped_column(Float, nullable=False)
    economics_version: Mapped[str] = mapped_column(String(40), nullable=False)
    model_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    # The exact response the user saw, so history never changes under them.
    result: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = created()


class Prediction(Base):
    __tablename__ = "predictions"
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("optimization_runs.id", ondelete="CASCADE"), primary_key=True)
    crop_key: Mapped[str] = mapped_column(ForeignKey("crops.key"), primary_key=True)
    yield_kg_per_ha: Mapped[float] = mapped_column(Float, nullable=False)
    profit_per_ha_inr: Mapped[float] = mapped_column(Float, nullable=False)


class Allocation(Base):
    __tablename__ = "allocations"
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("optimization_runs.id", ondelete="CASCADE"), primary_key=True)
    strategy: Mapped[str] = mapped_column(String(20), primary_key=True)
    crop_key: Mapped[str] = mapped_column(ForeignKey("crops.key"), primary_key=True)
    area_ha: Mapped[float] = mapped_column(Float, nullable=False)
    revenue_inr: Mapped[float] = mapped_column(Float, nullable=False)
    cost_inr: Mapped[float] = mapped_column(Float, nullable=False)
    profit_inr: Mapped[float] = mapped_column(Float, nullable=False)
    water_m3: Mapped[float] = mapped_column(Float, nullable=False)
