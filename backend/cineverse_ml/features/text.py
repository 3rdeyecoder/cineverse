"""Text preprocessing and embeddings (LEARNING_GUIDE chapter J).

Two embedding back-ends share one interface:

* LsaEmbedder  - TF-IDF followed by Truncated SVD (Latent Semantic Analysis).  Always
  available, fast, fully reproducible, trained only on the catalog's own text.
* SentenceTransformerEmbedder - a pretrained transformer (e.g. all-MiniLM-L6-v2).  Better
  at paraphrase ("makes me cry" ~ "tearjerker") but needs the model weights locally.

The query side of semantic search must use the *same* embedder that encoded the movies,
so the fitted embedder is saved inside the model artifact.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | {"movie", "movies", "film", "films", "want", "like", "something",
                                               "really", "recommend", "find", "give", "watch", "maybe", "kind"}


def clean_text(text: str | None) -> str:
    """Lower-case, strip accents and punctuation noise, collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = text.lower().replace("sci-fi", "scifi").replace("science fiction", "scifi")
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str | None, drop_stop: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(clean_text(text))
    return [t for t in toks if not drop_stop or t not in STOP_WORDS]


def tag_analyzer(tags: list[str]) -> list[str]:
    """Each community tag / keyword is one token, so 'twist ending' stays a phrase."""
    return [clean_text(t) for t in tags if t]


def word_tfidf(max_features: int, min_df: int, ngram_max: int) -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=clean_text, tokenizer=tokenize, token_pattern=None, lowercase=False,
                           sublinear_tf=True, min_df=min_df, max_features=max_features,
                           ngram_range=(1, ngram_max))


def phrase_tfidf(min_df: int = 1) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=tag_analyzer, sublinear_tf=True, min_df=min_df)


class LsaEmbedder:
    name = "lsa"

    def __init__(self, n_components: int = 128, max_features: int = 20000, min_df: int = 2, seed: int = 42):
        self.vectorizer = word_tfidf(max_features, min_df, 2)
        self.n_components = n_components
        self.seed = seed
        self.svd: TruncatedSVD | None = None

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        X = self.vectorizer.fit_transform(docs)
        k = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed, algorithm="randomized", n_iter=7)
        Z = self.svd.fit_transform(X)
        return normalize(Z).astype(np.float32)

    def transform(self, docs: list[str]) -> np.ndarray:
        assert self.svd is not None, "embedder not fitted"
        return normalize(self.svd.transform(self.vectorizer.transform(docs))).astype(np.float32)

    @property
    def explained_variance(self) -> float:
        return float(self.svd.explained_variance_ratio_.sum()) if self.svd is not None else 0.0


class SentenceTransformerEmbedder:  # pragma: no cover - requires model weights
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # noqa: WPS433 (optional dependency)
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        return self.transform(docs)

    def transform(self, docs: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(docs, normalize_embeddings=True, batch_size=64), dtype=np.float32)

    def __getstate__(self):
        return {"model_name": self.model_name}

    def __setstate__(self, state):
        self.__init__(state["model_name"])


def make_embedder(cfg: dict):
    emb, txt = cfg["embedding"], cfg["text"]
    if emb.get("backend") == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(emb["sentence_transformer_model"])
        except Exception as exc:  # pragma: no cover
            print(f"  sentence-transformers unavailable ({exc}); falling back to LSA")
    return LsaEmbedder(txt["lsa_components"], txt["tfidf_max_features"], txt["tfidf_min_df"], cfg["random_seed"])
