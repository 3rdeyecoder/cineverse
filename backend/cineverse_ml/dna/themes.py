"""Themes: what a film is *about* or *who it centres* (as opposed to DNA, which is how it feels).

Like DNA, every theme is grounded in data, never assigned by hand:
  * observed evidence = tag-genome relevance for matching genome tags (when the genome has
    such a tag) and/or MovieLens community tags matching the theme's patterns;
  * estimates for films without evidence = a logistic-regression classifier trained on
    films that have evidence, using genres + ALS item factors (who watches it) + year.
    Estimates carry provenance "estimated" and explanations say so.

Why Black cinema needs the classifier: the tag genome has no tag for it, and its
"black comedy" tag means dark humour.  Viewers do tag films "african american",
"black cast", "black culture", "hood film", "blaxploitation", "spike lee" - but
coverage is patchy (Friday and House Party are tagged; Coming to America is not).
Viewing patterns fill the gaps; the label tells users which is which.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Theme:
    key: str
    label: str
    query_terms: tuple[str, ...]                 # phrases users type (matched on word boundaries)
    tag_pattern: str = ""                        # regex over normalised community tags
    genome_tags: tuple[str, ...] = field(default_factory=tuple)
    exclude_pattern: str = ""                    # tags that look similar but mean something else


THEMES: tuple[Theme, ...] = (
    Theme("black_cinema", "Black cinema",
          ("black film", "black films", "black movie", "black movies", "black cinema", "black cast",
           "black comedy", "black comedies", "black culture", "black led", "black-led", "black director",
           "black actors", "black actor", "black actress", "african american", "african-american",
           "hood movie", "hood movies", "hood film", "hood films", "blaxploitation", "black romance",
           "black family", "black drama", "black classic", "black classics"),
          tag_pattern=r"(african.?american|^black (cast|culture|director|lead|lead character|actors?|actress|"
                      r"protagonist|family|history|power|filmmaker|writer|producer|lives matter)$|"
                      r"all.?black cast|blaxploitation|hood film|^hood$|harlem|spike lee|tyler perry|"
                      r"civil rights|black lives matter)",
          genome_tags=("blaxploitation",),
          exclude_pattern=r"(nude black|black and white|black comedy|warsaw)"),
    Theme("standup", "Stand-up comedy",
          ("stand up comedy", "stand-up comedy", "standup comedy", "stand up", "stand-up", "standup",
           "comedy special", "comedy specials", "stand up special", "stand-up special", "comedian", "comedians"),
          r"(stand.?up|comedy special|^comedians?$)", ("stand-up comedy",)),
    Theme("christmas", "Christmas", ("christmas", "xmas", "holiday movie", "holiday movies", "holiday film"),
          r"(christmas|xmas|santa claus)", ("christmas",)),
    Theme("high_school", "High school", ("high school", "highschool", "teen movie", "teen movies", "teenagers"),
          r"(high school|teen movie|prom)", ("high school", "teen movie", "teenager")),
    Theme("time_travel", "Time travel", ("time travel", "time-travel", "time loop"),
          r"(time travel|time loop)", ("time travel", "time loop")),
    Theme("zombies", "Zombies", ("zombie", "zombies", "undead"), r"(zombie)", ("zombie", "zombies")),
    Theme("superhero", "Superheroes", ("superhero", "superheroes", "super hero", "comic book", "marvel", "dc comics"),
          r"(superhero|comic book|marvel|dc comics)", ("superhero", "superheroes", "comic book", "comics")),
    Theme("lgbtq", "LGBTQ+", ("lgbt", "lgbtq", "lgbtq+", "gay", "lesbian", "queer", "trans", "transgender"),
          r"(lgbt|queer|lesbian|^gay|gay (character|romance|relationship|theme)|transgender)",
          ("gay", "gay character", "homosexuality", "queer", "lesbian")),
    Theme("true_story", "True story", ("true story", "based on a true story", "real events", "real life events",
                                       "biopic", "biography"),
          r"(true story|based on (a )?true|biopic|biography|real events)",
          ("based on a true story", "based on true story", "true story", "biography", "biopic")),
    Theme("sports", "Sports", ("sports", "sport", "basketball", "football", "baseball", "boxing", "soccer"),
          r"(sports?$|basketball|football|baseball|boxing|soccer|hockey)",
          ("sports", "basketball", "football", "baseball", "boxing", "sport")),
    Theme("hip_hop", "Hip hop & music", ("hip hop", "hip-hop", "rap music", "rapper", "musician", "band"),
          r"(hip.?hop|rap music|rapper)", ("hip hop", "music", "musicians")),
    Theme("anime", "Anime", ("anime",), r"(^anime$)", ("anime",)),
    Theme("dogs", "Dogs", ("dog movie", "dog movies", "dogs", "a dog", "puppy"), r"(^dogs?$|puppy)", ("dog", "dogs")),
    Theme("space", "Space", ("outer space", "space travel", "astronaut", "astronauts", "space movie"),
          r"(space travel|outer space|astronaut)", ("space", "space travel", "astronauts")),
    Theme("heist", "Heists", ("heist", "heists", "robbery", "bank robbery", "con artist"),
          r"(heist|robbery|con artist|con men)", ("heist", "robbery", "con artists", "bank robbery")),
    Theme("war_history", "Historical", ("historical", "history", "period piece", "period drama"),
          r"(historical|period piece|history)", ("history", "historical", "period piece")),
)
THEME_KEYS = tuple(t.key for t in THEMES)
TARGET_PRECISION = 0.85
THEME_BY_KEY = {t.key: t for t in THEMES}


@dataclass
class ThemeResult:
    keys: tuple[str, ...]
    scores: np.ndarray          # n x T in [0,1]
    provenance: np.ndarray      # 2 observed, 1 estimated, 0 none
    evidence_tags: list[dict]   # per movie: {theme: [matching tags]}
    model_card: dict


def _tag_scores(tag_lists: list[list[str]]) -> tuple[np.ndarray, list[dict]]:
    n, T = len(tag_lists), len(THEMES)
    out = np.zeros((n, T), np.float32)
    ev: list[dict] = [{} for _ in range(n)]
    pats = [(re.compile(t.tag_pattern) if t.tag_pattern else None,
             re.compile(t.exclude_pattern) if t.exclude_pattern else None) for t in THEMES]
    for i, tags in enumerate(tag_lists):
        if not tags:
            continue
        counts: dict[str, int] = {}
        for tag in tags:
            counts[tag] = counts.get(tag, 0) + 1
        for j, (p, x) in enumerate(pats):
            if p is None:
                continue
            hit = {tg: c for tg, c in counts.items() if p.search(tg) and not (x and x.search(tg))}
            c = sum(hit.values())
            if c:
                # count term: 1 tag -> 0.39, 2 -> 0.63, 5 -> 0.92;  share term: a couple of matching tags among
                # thousands (Pulp Fiction) is noise, so evidence must also be >= 0.5% of the film's tag applications
                share = c / len(tags)
                out[i, j] = (1 - np.exp(-c / 2.0)) * min(1.0, share / 0.005)
                ev[i][THEMES[j].key] = sorted(hit, key=lambda k: -hit[k])[:3]
    return out, ev


def _genome_scores(genome: np.ndarray | None, names: list[str] | None) -> tuple[np.ndarray, dict]:
    n = 0 if genome is None else genome.shape[0]
    out = np.full((n, len(THEMES)), np.nan, np.float32)
    used = {}
    if genome is None:
        return out, used
    idx = {nm.lower(): k for k, nm in enumerate(names or [])}
    has = ~np.isnan(genome[:, 0])
    for j, t in enumerate(THEMES):
        cols = [idx[g] for g in t.genome_tags if g in idx]
        if cols:
            used[t.key] = [names[c] for c in cols]
            out[has, j] = genome[has][:, cols].max(axis=1)
    return out, used


def compute_themes(tag_lists, clf_features: np.ndarray, genome: np.ndarray | None, genome_names: list[str] | None,
                   seed: int = 42, min_pos: int = 25) -> ThemeResult:
    tag_s, evidence = _tag_scores(tag_lists)
    gen_s, used = _genome_scores(genome, genome_names)
    n, T = tag_s.shape
    if gen_s.shape[0] == 0:
        gen_s = np.full((n, T), np.nan, np.float32)
    has_g = ~np.isnan(gen_s)
    observed = np.where(has_g, np.maximum(np.nan_to_num(gen_s), tag_s), tag_s)
    n_tags = np.array([len(t) for t in tag_lists])
    scores = observed.copy()
    prov = np.where(observed >= 0.35, 2, 0).astype(np.int8)
    card: dict = {"method": "observed tag-genome / viewer-tag evidence; logistic regression on genres + ALS item "
                            "factors + year for films without evidence", "themes": {}}
    for j, t in enumerate(THEMES):
        pos = observed[:, j] >= 0.6
        # negatives: films we know well enough that missing evidence is meaningful
        neg = (observed[:, j] < 0.05) & ((n_tags >= 8) | (has_g[:, j] & (np.nan_to_num(gen_s[:, j]) < 0.15)))
        info = {"positives": int(pos.sum()), "negatives": int(neg.sum()), "genome_tags": used.get(t.key, [])}
        if pos.sum() < min_pos or neg.sum() < min_pos:
            info["status"] = "observed_only_insufficient_labels"
            card["themes"][t.key] = info
            continue
        rng = np.random.default_rng(seed)
        neg_idx = np.where(neg)[0]
        if len(neg_idx) > 20 * pos.sum():                     # keep classes within 1:20 for stable fitting
            neg_idx = rng.choice(neg_idx, size=int(20 * pos.sum()), replace=False)
        rows = np.concatenate([np.where(pos)[0], neg_idx])
        y = np.concatenate([np.ones(pos.sum()), np.zeros(len(neg_idx))])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
        prob = cross_val_predict(model, clf_features[rows], y, method="predict_proba",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed))[:, 1]
        info["cv_roc_auc"] = round(float(roc_auc_score(y, prob)), 4)
        # Precision-first: only estimate above the lowest threshold whose cross-validated precision is >= 85%
        # (with at least 10 true positives).  A wrong theme label is worse than a missing one.
        thr = None
        for cand in np.arange(0.5, 0.995, 0.01):
            sel = prob >= cand
            if sel.sum() and y[sel].sum() >= 10 and y[sel].mean() >= TARGET_PRECISION:
                thr = float(cand)
                break
        if thr is None:
            info["status"] = "observed_only_classifier_not_precise_enough"
            card["themes"][t.key] = info
            continue
        sel = prob >= thr
        info.update({"threshold": round(thr, 2), "cv_precision_at_threshold": round(float(y[sel].mean()), 3),
                     "cv_recall_at_threshold": round(float(y[sel].sum() / y.sum()), 3)})
        model.fit(clf_features[rows], y)
        est = model.predict_proba(clf_features)[:, 1].astype(np.float32)
        # estimates only fill in where there is no observed evidence, and are capped below observed scores
        fill = (observed[:, j] < 0.35) & (est >= thr)
        # Sanity check for distribution shift: the classifier is trained on well-tagged films, which are not
        # representative of the rest of the catalogue.  If it would label more new films than half the films we
        # have evidence for, its cross-validated precision clearly does not transfer, so we do not use it.
        if fill.sum() > 0.5 * pos.sum():
            info.update({"status": "observed_only_estimates_failed_sanity_check", "would_have_estimated": int(fill.sum())})
            card["themes"][t.key] = info
            continue
        scores[fill, j] = np.maximum(scores[fill, j], 0.85 * est[fill])
        prov[fill, j] = np.where(prov[fill, j] == 2, 2, 1)
        info["estimated_films"] = int(fill.sum())
        info["status"] = "modelled"
        card["themes"][t.key] = info
    return ThemeResult(THEME_KEYS, scores.astype(np.float32), prov, evidence, card)


def match_query_themes(text: str) -> list[tuple[str, str, int]]:
    """Return (theme_key, matched phrase, start position) for theme phrases in normalised query text."""
    padded = f" {text} "
    found: dict[str, tuple[str, int]] = {}
    for t in THEMES:
        for phrase in sorted(t.query_terms, key=len, reverse=True):
            m = re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", padded)
            if m:
                found[t.key] = (phrase, m.start() - 1)
                break
    return [(k, p, s) for k, (p, s) in found.items()]
