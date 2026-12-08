"""Movie DNA dimensions and the vocabulary that grounds them.

Why a lexicon?  Subjective qualities ("emotional", "mind-bending") are not columns in
MovieLens or TMDB.  They *are* present in community tags written by real viewers
(MovieLens tags.csv, and the tag genome in the larger MovieLens releases).  Each DNA
dimension is therefore defined as a documented set of tag terms.  A movie's observed
score on a dimension is the share of its tag applications that match that dimension's
terms.  Nothing is assigned by hand to individual movies.

The same lexicon lets the search engine map words in a user's request ("something that
messes with my head") onto the dimensions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DnaDimension:
    key: str
    label: str
    description: str
    tag_terms: tuple[str, ...]          # substrings matched against normalised community tags
    query_terms: tuple[str, ...] = field(default_factory=tuple)  # extra phrasings users type


DNA_DIMENSIONS: tuple[DnaDimension, ...] = (
    DnaDimension(
        "mind_bending", "Mind-Bending",
        "Non-linear, reality-questioning or puzzle-box storytelling.",
        ("mind-bending", "mindfuck", "mind bending", "twist", "nonlinear", "non-linear", "surreal",
         "complicated", "complex plot", "time travel", "dreamlike", "reality", "trippy", "paradox",
         "alternate reality", "memory loss", "unreliable narrator", "puzzle"),
        ("mind bending", "mind-bending", "messes with my head", "mess with my head", "trippy",
         "twisty", "twist", "unexpected ending", "surprise ending", "unpredictable", "confusing",
         "puzzle", "unusual narrative", "non linear", "nonlinear", "reality bending"),
    ),
    DnaDimension(
        "emotional", "Emotional",
        "Moving, poignant, tear-jerking or deeply felt.",
        ("emotional", "tearjerker", "sad", "touching", "heartwarming", "heartbreaking", "moving",
         "poignant", "bittersweet", "melancholy", "grief", "tear jerker", "depressing", "feel-good",
         "uplifting", "loss"),
        ("emotional", "emotionally", "make me cry", "cry", "tearjerker", "moving", "touching",
         "heartfelt", "heartwarming", "heartbreaking", "poignant", "feel something", "sad"),
    ),
    DnaDimension(
        "suspense", "Suspenseful",
        "Tension, dread and edge-of-seat pacing.",
        ("suspense", "tense", "thriller", "tension", "edge of seat", "nail-biting", "gripping",
         "psychological", "paranoia", "claustrophobic", "intense", "cat and mouse", "creepy"),
        ("suspense", "suspenseful", "tense", "tension", "gripping", "edge of my seat", "nail biting",
         "psychological tension", "thrilling", "intense"),
    ),
    DnaDimension(
        "dark", "Dark",
        "Bleak, violent or morally grim tone.",
        ("dark", "bleak", "violent", "violence", "disturbing", "grim", "brutal", "noir", "gritty",
         "nihilism", "dystopia", "dystopian", "serial killer", "revenge"),
        ("dark", "bleak", "gritty", "grim", "disturbing", "brutal", "noir", "dystopian"),
    ),
    DnaDimension(
        "funny", "Funny",
        "Comedic, witty or absurd.",
        ("funny", "comedy", "hilarious", "humor", "humour", "witty", "quirky", "satire", "parody",
         "dark comedy", "absurd", "comedic", "silly", "clever dialogue"),
        ("funny", "hilarious", "make me laugh", "laugh", "comedy", "witty", "lighthearted", "light hearted",
         "quirky", "silly"),
    ),
    DnaDimension(
        "visual", "Visually Distinctive",
        "Striking cinematography, design or animation.",
        ("visually", "cinematography", "beautiful", "stylized", "atmospheric", "stunning", "visual",
         "gorgeous", "colorful", "imagery", "artistic", "aesthetic", "beautifully shot", "special effects"),
        ("visually", "visual", "beautiful", "cinematography", "stunning", "gorgeous", "stylish",
         "atmospheric", "aesthetic", "artistic", "beautifully shot", "look amazing"),
    ),
    DnaDimension(
        "cerebral", "Thought-Provoking",
        "Philosophical, intellectually demanding, lingers afterwards.",
        ("thought-provoking", "thought provoking", "philosophical", "philosophy", "intelligent",
         "cerebral", "existential", "smart", "intellectual", "social commentary", "ambiguous",
         "psychology", "artificial intelligence", "meditative", "slow burn"),
        ("thought provoking", "thought-provoking", "philosophical", "challenge my thinking",
         "challenges my thinking", "makes me think", "leave me thinking", "intellectually", "intelligent",
         "smart", "cerebral", "existential", "deep", "complex storytelling", "complex"),
    ),
    DnaDimension(
        "kinetic", "Fast-Paced",
        "Action-heavy, kinetic, high momentum.",
        ("action", "fast-paced", "fast paced", "adrenaline", "explosions", "fight", "chase",
         "car chase", "martial arts", "shootout", "heist", "adventure", "spectacle"),
        ("action", "fast paced", "fast-paced", "adrenaline", "exciting", "explosions", "high energy",
         "fun ride", "thrill ride"),
    ),
    DnaDimension(
        "romantic", "Romantic",
        "Love stories and relationships at the centre.",
        ("romance", "romantic", "love story", "love", "relationships", "chick flick", "falling in love"),
        ("romantic", "romance", "love story", "date night", "falling in love"),
    ),
)

DNA_KEYS: tuple[str, ...] = tuple(d.key for d in DNA_DIMENSIONS)
DNA_BY_KEY = {d.key: d for d in DNA_DIMENSIONS}

MOVIELENS_GENRES: tuple[str, ...] = (
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western",
)

# Words users type -> MovieLens genre labels.
GENRE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "Action": ("action",),
    "Adventure": ("adventure", "quest", "journey"),
    "Animation": ("animation", "animated", "cartoon", "anime"),
    "Children": ("kids", "children", "family", "family friendly", "family-friendly"),
    "Comedy": ("comedy", "comedies", "funny", "rom com", "romcom"),
    "Crime": ("crime", "gangster", "mob", "heist", "detective"),
    "Documentary": ("documentary", "documentaries", "true story", "real life", "nonfiction"),
    "Drama": ("drama", "dramatic"),
    "Fantasy": ("fantasy", "magic", "magical", "fairy tale"),
    "Film-Noir": ("noir", "film noir", "film-noir"),
    "Horror": ("horror", "scary", "terrifying", "frightening"),
    "Musical": ("musical", "musicals", "singing"),
    "Mystery": ("mystery", "mysteries", "whodunit", "whodunnit"),
    "Romance": ("romance", "romantic", "love story"),
    "Sci-Fi": ("science fiction", "sci-fi", "sci fi", "scifi", "space", "futuristic", "aliens", "robots"),
    "Thriller": ("thriller", "thrillers", "psychological thriller"),
    "War": ("war", "wartime", "military", "battle"),
    "Western": ("western", "westerns", "cowboy", "cowboys"),
}

_NORM_RE = re.compile(r"[^a-z0-9\s\-']+")


def normalise_tag(tag: str) -> str:
    return re.sub(r"\s+", " ", _NORM_RE.sub(" ", str(tag).lower())).strip()


def tag_dimension_hits(tag: str) -> list[str]:
    """Return the DNA dimension keys a single community tag provides evidence for."""
    t = normalise_tag(tag)
    if not t:
        return []
    return [d.key for d in DNA_DIMENSIONS if any(term in t for term in d.tag_terms)]
