"""Request/response schemas (pydantic v2).  These drive validation and the OpenAPI docs."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from cineverse_ml.dna.lexicon import MOVIELENS_GENRES


# ------------------------------------------------------------------ auth
def _strong_password(v: str) -> str:
    if v.lower() == v or v.upper() == v or not any(c.isdigit() for c in v):
        raise ValueError("Password needs upper- and lower-case letters and at least one digit")
    return v


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    display_name: str = Field(min_length=1, max_length=80)

    @field_validator("password")
    @classmethod
    def strong(cls, v: str) -> str:
        return _strong_password(v)

    @field_validator("display_name")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Display name cannot be blank")
        return v


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: "MeOut"


class ResetRequestIn(BaseModel):
    email: EmailStr


class ResetConfirmIn(BaseModel):
    token: str = Field(min_length=10, max_length=200)
    new_password: str = Field(min_length=10, max_length=128)

    @field_validator("new_password")
    @classmethod
    def strong(cls, v: str) -> str:
        return _strong_password(v)


class ChangePasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=10, max_length=128)

    @field_validator("new_password")
    @classmethod
    def strong(cls, v: str) -> str:
        return _strong_password(v)


class DeleteAccountIn(BaseModel):
    password: str


# ------------------------------------------------------------------ users
class PreferencesOut(BaseModel):
    favorite_genres: list[str]
    discovery_level: float
    onboarding_complete: bool


class MeOut(BaseModel):
    id: int
    email: str
    display_name: str
    bio: str | None = None
    avatar_hue: int
    created_at: datetime
    preferences: PreferencesOut
    stats: dict = Field(default_factory=dict)


class ProfilePatch(BaseModel):
    display_name: str | None = Field(None, min_length=1, max_length=80)
    bio: str | None = Field(None, max_length=500)
    avatar_hue: int | None = Field(None, ge=0, le=359)


class PreferencesIn(BaseModel):
    favorite_genres: list[str] = Field(default_factory=list, max_length=19)
    discovery_level: float = Field(0.5, ge=0, le=1)
    onboarding_complete: bool | None = None

    @field_validator("favorite_genres")
    @classmethod
    def valid(cls, v: list[str]) -> list[str]:
        bad = [g for g in v if g not in MOVIELENS_GENRES]
        if bad:
            raise ValueError(f"Unknown genres: {bad}")
        return list(dict.fromkeys(v))


# ------------------------------------------------------------------ movies
class DnaTrait(BaseModel):
    key: str
    label: str
    score: float
    provenance: Literal["observed", "estimated", "none"]


class MovieCard(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    year: int | None
    genres: list[str]
    runtime: int | None = None
    poster_url: str | None = None
    backdrop_url: str | None = None
    bayes_rating: float | None = None
    rating_mean: float | None = None
    rating_count: int = 0
    top_traits: list[str] = Field(default_factory=list)


class MovieDetail(MovieCard):
    overview: str | None = None
    director: str | None = None
    cast: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    community_tags: list[tuple[str, int]] = Field(default_factory=list)
    genome_tags: list[str] = Field(default_factory=list)
    certification: str | None = None
    tmdb_vote_average: float | None = None
    tmdb_vote_count: int | None = None
    imdb_id: str | None = None
    tmdb_id: int | None = None
    metadata_source: str = "movielens"
    dna: list[DnaTrait] = Field(default_factory=list)
    cluster: dict | None = None
    in_catalog_model: bool = True


class UserMovieState(BaseModel):
    rating: float | None = None
    liked: bool = False
    disliked: bool = False
    watched: bool = False
    favorite: bool = False
    not_interested: bool = False
    in_watchlist: bool = False


class RatingIn(BaseModel):
    rating: float = Field(ge=0.5, le=5.0)

    @field_validator("rating")
    @classmethod
    def half_steps(cls, v: float) -> float:
        if (v * 2) % 1 != 0:
            raise ValueError("Ratings use half-star steps (0.5 to 5.0)")
        return v


class Page(BaseModel):
    items: list
    total: int
    page: int
    page_size: int


# ------------------------------------------------------------------ discovery
class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    refinements: list[str] = Field(default_factory=list, max_length=8)
    limit: int = Field(20, ge=1, le=50)
    exclude_rated: bool = True


class WatchlistIn(BaseModel):
    movie_id: int
    note: str | None = Field(None, max_length=280)


class WatchlistPatch(BaseModel):
    note: str | None = Field(None, max_length=280)


TokenOut.model_rebuild()
