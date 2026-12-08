"""PostgreSQL schema (SQLAlchemy 2.0 declarative).  Documented in docs/DATABASE.md.

Design notes
* Movie ids are the MovieLens movieId (stable public identifier, preserves lineage).
* MovieLens research ratings are NOT stored here: 33M rows belong in the offline
  parquet files.  `movies` keeps their aggregates; `ratings` holds CINEVERSE users' ratings.
* Large model artifacts live on disk (data/artifacts); `model_versions` stores pointers.
* Every user-owned table cascades on user deletion (account deletion removes everything).
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (BigInteger, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, Numeric,
                        SmallInteger, String, Text, UniqueConstraint, func, text)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(),
                                                 onupdate=func.now(), nullable=False)


# ------------------------------------------------------------------------------ users
class User(TimestampMixin, Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"), nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    profile: Mapped["UserProfileRow"] = relationship(back_populates="user", uselist=False, cascade="all, delete-orphan",
                                                     passive_deletes=True)
    preferences: Mapped["UserPreference"] = relationship(back_populates="user", uselist=False,
                                                         cascade="all, delete-orphan", passive_deletes=True)
    __table_args__ = (Index("uq_users_email_lower", func.lower(email), unique=True),)


class UserProfileRow(TimestampMixin, Base):
    __tablename__ = "user_profiles"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(80), nullable=False)
    bio: Mapped[str | None] = mapped_column(String(500))
    avatar_hue: Mapped[int] = mapped_column(SmallInteger, default=262, server_default="262", nullable=False)
    user: Mapped[User] = relationship(back_populates="profile")


class UserPreference(TimestampMixin, Base):
    __tablename__ = "user_preferences"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    favorite_genres: Mapped[list[str]] = mapped_column(ARRAY(String(32)), default=list, server_default="{}",
                                                       nullable=False)
    discovery_level: Mapped[float] = mapped_column(Float, default=0.5, server_default="0.5", nullable=False)
    onboarding_complete: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"),
                                                      nullable=False)
    user: Mapped[User] = relationship(back_populates="preferences")
    __table_args__ = (CheckConstraint("discovery_level >= 0 AND discovery_level <= 1", name="ck_discovery_level"),)


class UserSession(Base):
    """Refresh-token sessions (hash only)."""
    __tablename__ = "user_sessions"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    family: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))   # set when replaced by refresh
    user_agent: Mapped[str | None] = mapped_column(String(255))


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# ------------------------------------------------------------------------------ catalogue
class Movie(Base):
    __tablename__ = "movies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)   # MovieLens movieId
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    year: Mapped[int | None] = mapped_column(SmallInteger)
    tmdb_id: Mapped[int | None] = mapped_column(Integer, index=True)   # not unique: MovieLens maps a few movieIds to one TMDB id
    imdb_id: Mapped[str | None] = mapped_column(String(16))
    rating_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    rating_mean: Mapped[float | None] = mapped_column(Float)
    bayes_rating: Mapped[float | None] = mapped_column(Float)
    popularity_pct: Mapped[float | None] = mapped_column(Float)
    cluster_id: Mapped[int | None] = mapped_column(SmallInteger)
    # recent releases added from TMDB: no (or too few) MovieLens ratings, recommended on content alone
    content_only: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"), nullable=False)
    quality_source: Mapped[str] = mapped_column(String(16), default="movielens", server_default="movielens",
                                                nullable=False)
    search_title: Mapped[str] = mapped_column(String(300), nullable=False)          # lower-cased, accent-free
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    genres: Mapped[list["Genre"]] = relationship(secondary="movie_genres", lazy="selectin", order_by="Genre.name")
    meta: Mapped["MovieMetadata"] = relationship(uselist=False, lazy="joined", cascade="all, delete-orphan")
    __table_args__ = (
        Index("ix_movies_bayes", bayes_rating.desc()),
        Index("ix_movies_year", year),
        Index("ix_movies_search_title_trgm", search_title, postgresql_using="gin",
              postgresql_ops={"search_title": "gin_trgm_ops"}),
    )


class Genre(Base):
    __tablename__ = "genres"
    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)


class MovieGenre(Base):
    __tablename__ = "movie_genres"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), primary_key=True)
    genre_id: Mapped[int] = mapped_column(ForeignKey("genres.id", ondelete="CASCADE"), primary_key=True, index=True)


class MovieMetadata(Base):
    __tablename__ = "movie_metadata"
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), primary_key=True)
    overview: Mapped[str | None] = mapped_column(Text)
    runtime: Mapped[int | None] = mapped_column(SmallInteger)
    director: Mapped[str | None] = mapped_column(String(200))
    cast_names: Mapped[list | None] = mapped_column(JSONB)
    keywords: Mapped[list | None] = mapped_column(JSONB)
    community_tags: Mapped[list | None] = mapped_column(JSONB)    # [[tag, count], ...]
    genome_tags: Mapped[list | None] = mapped_column(JSONB)       # top genome tags
    poster_path: Mapped[str | None] = mapped_column(String(200))
    backdrop_path: Mapped[str | None] = mapped_column(String(200))
    certification: Mapped[str | None] = mapped_column(String(16))
    tmdb_vote_average: Mapped[float | None] = mapped_column(Float)
    tmdb_vote_count: Mapped[int | None] = mapped_column(Integer)
    metadata_source: Mapped[str] = mapped_column(String(32), nullable=False, default="movielens")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(),
                                                 onupdate=func.now(), nullable=False)


# ------------------------------------------------------------------------------ user activity
class Rating(TimestampMixin, Base):
    __tablename__ = "ratings"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True)
    rating: Mapped[float] = mapped_column(Numeric(2, 1), nullable=False)
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", name="uq_ratings_user_movie"),
        CheckConstraint("rating >= 0.5 AND rating <= 5.0 AND (rating * 2) = floor(rating * 2)", name="ck_rating_range"),
        Index("ix_ratings_user_created", "user_id", "created_at"),
    )


class Watchlist(TimestampMixin, Base):
    __tablename__ = "watchlists"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    is_default: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"), nullable=False)
    __table_args__ = (UniqueConstraint("user_id", "name", name="uq_watchlists_user_name"),)


class WatchlistItem(Base):
    __tablename__ = "watchlist_items"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    watchlist_id: Mapped[int] = mapped_column(ForeignKey("watchlists.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False)
    note: Mapped[str | None] = mapped_column(String(280))
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (UniqueConstraint("watchlist_id", "movie_id", name="uq_watchlist_items"),)


INTERACTION_TYPES = ("like", "dislike", "watched", "not_interested", "favorite")


class UserInteraction(Base):
    """Current state of binary interactions (one row per user/movie/type)."""
    __tablename__ = "user_interactions"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False)
    type: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        UniqueConstraint("user_id", "movie_id", "type", name="uq_interactions"),
        CheckConstraint("type IN ('like','dislike','watched','not_interested','favorite')", name="ck_interaction_type"),
        Index("ix_interactions_user_type", "user_id", "type"),
    )


class UserEvent(Base):
    """Append-only discovery history (searches, detail views, recommendation clicks)."""
    __tablename__ = "user_events"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    type: Mapped[str] = mapped_column(String(24), nullable=False)
    movie_id: Mapped[int | None] = mapped_column(ForeignKey("movies.id", ondelete="SET NULL"))
    payload: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (Index("ix_user_events_user_created", "user_id", "created_at"),)


class RecommendationHistory(Base):
    __tablename__ = "recommendation_history"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy: Mapped[str] = mapped_column(String(24), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    items: Mapped[list] = mapped_column(JSONB, nullable=False)          # [{movie_id, score, primary_signal}]
    context: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (Index("ix_rec_history_user_created", "user_id", "created_at"),)


# ------------------------------------------------------------------------------ ML registry
class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(128), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(16), nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(500), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"), nullable=False)
    synthetic_data: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"), nullable=False)
    model_card: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ModelExperiment(Base):
    __tablename__ = "model_experiments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(128), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(16), nullable=False)
    split: Mapped[dict] = mapped_column(JSONB, nullable=False)
    results: Mapped[dict] = mapped_column(JSONB, nullable=False)
    record: Mapped[dict] = mapped_column(JSONB, nullable=False)
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    tag: Mapped[str | None] = mapped_column(String(64))
