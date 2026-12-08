"""Synthetic development dataset in the exact MovieLens (ml-latest-small) file format.

PURPOSE AND HONESTY NOTE
------------------------
This generator exists because the build environment could not reach grouplens.org.
It lets every pipeline stage, model and test run end to end.  Everything it produces is
invented: titles, people, plots and ratings.  The output directory carries a
DATASET_CARD.json with ``"synthetic": true`` and the API reports ``data_mode: synthetic``
so the UI shows a "Demo data" banner.  Never present results trained on this data as
facts about real films.

How it works (a generative latent-factor model):
  1. Each movie is drawn from an *archetype* (e.g. cerebral sci-fi) that sets genre
     probabilities and a prior over the 9 Movie DNA dimensions.
  2. Each user has a taste vector over the same dimensions plus a rating bias.
  3. rating = global_mean + user_bias + movie_quality + taste . movie_dna + noise,
     rounded to MovieLens half-star steps.  Users pick movies with probability that
     grows with popularity and taste match (selection bias, like real data).
  4. Community tags are emitted from each movie's strongest DNA dimensions using
     the same vocabulary real MovieLens users use, so the tag-based DNA pipeline has
     realistic, sparse evidence to learn from.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from cineverse_ml.dna.lexicon import DNA_KEYS

ARCHETYPES = {
    "cerebral_scifi": dict(genres={"Sci-Fi": .95, "Drama": .5, "Mystery": .35, "Thriller": .3, "Adventure": .2},
                           dna=dict(mind_bending=.8, cerebral=.85, visual=.7, emotional=.45, suspense=.4), weight=.08,
                           runtime=(128, 18)),
    "space_adventure": dict(genres={"Sci-Fi": .9, "Adventure": .85, "Action": .7, "IMAX": .2},
                            dna=dict(kinetic=.8, visual=.75, funny=.25, emotional=.3), weight=.06, runtime=(124, 15)),
    "psych_thriller": dict(genres={"Thriller": .95, "Mystery": .6, "Crime": .45, "Drama": .5},
                           dna=dict(suspense=.9, dark=.65, mind_bending=.55, cerebral=.45), weight=.10, runtime=(112, 14)),
    "crime_saga": dict(genres={"Crime": .95, "Drama": .8, "Thriller": .4, "Action": .25},
                       dna=dict(dark=.8, suspense=.55, kinetic=.35, cerebral=.3), weight=.08, runtime=(138, 22)),
    "tearjerker": dict(genres={"Drama": .97, "Romance": .5, "War": .1},
                       dna=dict(emotional=.92, romantic=.45, cerebral=.35), weight=.10, runtime=(118, 16)),
    "romcom": dict(genres={"Comedy": .92, "Romance": .9},
                   dna=dict(romantic=.85, funny=.75, emotional=.35), weight=.08, runtime=(102, 10)),
    "broad_comedy": dict(genres={"Comedy": .98, "Adventure": .15, "Crime": .1},
                         dna=dict(funny=.9, kinetic=.25), weight=.10, runtime=(98, 10)),
    "action_blockbuster": dict(genres={"Action": .97, "Adventure": .55, "Thriller": .45, "Sci-Fi": .2, "IMAX": .15},
                               dna=dict(kinetic=.92, visual=.45, suspense=.4, funny=.2), weight=.10, runtime=(121, 14)),
    "family_animation": dict(genres={"Animation": .9, "Children": .85, "Comedy": .6, "Fantasy": .45, "Adventure": .5},
                             dna=dict(funny=.6, visual=.7, emotional=.5), weight=.06, runtime=(94, 9)),
    "horror": dict(genres={"Horror": .97, "Thriller": .5, "Mystery": .25},
                   dna=dict(suspense=.75, dark=.8, visual=.3), weight=.07, runtime=(97, 10)),
    "arthouse": dict(genres={"Drama": .9, "Fantasy": .2, "Mystery": .2},
                     dna=dict(cerebral=.8, visual=.8, mind_bending=.45, emotional=.5), weight=.05, runtime=(115, 22)),
    "war_epic": dict(genres={"War": .95, "Drama": .85, "Action": .45},
                     dna=dict(emotional=.7, dark=.6, kinetic=.45, visual=.4), weight=.04, runtime=(147, 20)),
    "documentary": dict(genres={"Documentary": .98},
                        dna=dict(cerebral=.7, emotional=.4), weight=.04, runtime=(96, 14)),
    "western": dict(genres={"Western": .97, "Action": .4, "Drama": .4},
                    dna=dict(dark=.45, kinetic=.45, visual=.55), weight=.02, runtime=(118, 16)),
    "musical": dict(genres={"Musical": .95, "Romance": .4, "Comedy": .45, "Drama": .3},
                    dna=dict(romantic=.5, funny=.45, visual=.6, emotional=.5), weight=.02, runtime=(112, 14)),
}

_ADJ = ["Silent", "Hollow", "Crimson", "Last", "Glass", "Distant", "Burning", "Quiet", "Broken", "Golden", "Hidden",
        "Endless", "Paper", "Neon", "Iron", "Velvet", "Fading", "Midnight", "Northern", "Wild", "Bright", "Lost",
        "Second", "Shattered", "Electric", "Small", "Lonely", "Restless", "Winter", "Infinite"]
_NOUN = ["Horizon", "Signal", "Harbor", "Garden", "Orbit", "Mirror", "Kingdom", "River", "Archive", "Frontier",
         "Lighthouse", "Machine", "Season", "Witness", "Echo", "Labyrinth", "Engine", "Promise", "Atlas", "Tide",
         "Station", "Covenant", "Meridian", "Parade", "Hourglass", "Compass", "Monument", "Canyon", "Lantern", "Fable"]
_FIRST = ["Mara", "Elias", "Noor", "Tobias", "Ines", "Kenji", "Lucia", "Oren", "Sasha", "Dario", "Amara", "Felix",
          "Hana", "Rafael", "Ylva", "Marcus", "Priya", "Jonah", "Clara", "Idris", "Sofia", "Anton", "Lena", "Theo"]
_LAST = ["Varga", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Castell", "Brenner", "Achebe", "Kovac", "Halloran",
         "Petrov", "Duarte", "Nakamura", "Sorensen", "Abara", "Wexler", "Ferreira", "Quill", "Rasmussen", "Iwu"]

_PLOT_OPENERS = {
    "cerebral_scifi": "A physicist aboard a failing research station",
    "space_adventure": "A reluctant pilot and a stolen starship crew",
    "psych_thriller": "A night-shift nurse who notices a pattern no one else sees",
    "crime_saga": "Three generations of a harbour-town family business",
    "tearjerker": "Two estranged siblings reunited by their father's illness",
    "romcom": "A wedding planner and the caterer she cannot stand",
    "broad_comedy": "A disastrous substitute teacher with a secret side hustle",
    "action_blockbuster": "A retired courier pulled into one last delivery",
    "family_animation": "A small lighthouse robot who dreams of the open sea",
    "horror": "A family renting a farmhouse for the summer",
    "arthouse": "A painter returning to the island where she grew up",
    "war_epic": "A field medic stranded behind the line",
    "documentary": "This documentary follows a community",
    "western": "A drifter arriving in a drought-stricken town",
    "musical": "A struggling jazz pianist and a stage dancer",
}
_DNA_PHRASES = {
    "mind_bending": ["begins to doubt which memories are real", "discovers that time is folding back on itself",
                     "pieces together a puzzle that rewrites everything before it"],
    "emotional": ["must confront grief and the cost of letting go", "learns what it means to forgive",
                  "faces a heartbreaking choice between love and duty"],
    "suspense": ["is hunted by someone who knows every move", "races against a clock that is running out",
                 "uncovers a conspiracy that tightens around them"],
    "dark": ["descends into a violent and morally bleak underworld", "is consumed by a quiet thirst for revenge",
             "confronts the brutality hidden beneath an ordinary town"],
    "funny": ["stumbles from one absurd misunderstanding to the next", "turns every catastrophe into a punchline",
              "leads a hilariously mismatched team"],
    "visual": ["through dreamlike landscapes of light and colour", "across breathtaking, painterly vistas",
               "in a world rendered with striking visual imagination"],
    "cerebral": ["while wrestling with questions of identity and consciousness",
                 "in a philosophical meditation on what makes us human",
                 "as the story asks what we owe to the future"],
    "kinetic": ["in a relentless sequence of chases and explosive set pieces", "fighting through a breakneck heist",
                "with nonstop action from the first scene to the last"],
    "romantic": ["and slowly falls in love against every odd", "while a tender romance blooms",
                 "rediscovering a love they thought they had lost"],
}
_TAG_VOCAB = {
    "mind_bending": ["mind-bending", "twist ending", "nonlinear", "surreal", "time travel", "complicated"],
    "emotional": ["emotional", "tearjerker", "touching", "bittersweet", "heartbreaking", "sad"],
    "suspense": ["suspense", "tense", "psychological", "gripping", "intense"],
    "dark": ["dark", "violent", "bleak", "disturbing", "gritty", "revenge"],
    "funny": ["funny", "hilarious", "witty", "quirky", "dark comedy"],
    "visual": ["visually appealing", "cinematography", "beautiful", "atmospheric", "stylized"],
    "cerebral": ["thought-provoking", "philosophical", "intelligent", "existential", "social commentary"],
    "kinetic": ["action", "fast-paced", "car chase", "heist", "adrenaline"],
    "romantic": ["romance", "love story", "romantic"],
}
_NOISE_TAGS = ["seen it", "remake", "based on a book", "soundtrack", "great acting", "overrated", "classic",
               "ending", "boring", "cult film", "long", "predictable"]


def generate(out_dir: Path, n_movies: int = 1400, n_users: int = 650, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    arche_names = list(ARCHETYPES)
    arche_w = np.array([ARCHETYPES[a]["weight"] for a in arche_names])
    arche_w /= arche_w.sum()
    n_dims = len(DNA_KEYS)

    directors = [f"{rng.choice(_FIRST)} {rng.choice(_LAST)}" for _ in range(160)]
    director_arch = {d: rng.choice(arche_names, p=arche_w) for d in directors}
    actors = sorted({f"{rng.choice(_FIRST)} {rng.choice(_LAST)}" for _ in range(900)})

    movies, meta = [], {}
    dna_mat = np.zeros((n_movies, n_dims))
    quality = rng.normal(0, 0.45, n_movies)
    popularity = rng.lognormal(0, 1.1, n_movies)
    used_titles: set[str] = set()
    for i in range(n_movies):
        mid = i + 1
        arch = rng.choice(arche_names, p=arche_w)
        spec = ARCHETYPES[arch]
        genres = [g for g, p in spec["genres"].items() if rng.random() < p] or [next(iter(spec["genres"]))]
        prior = np.array([spec["dna"].get(k, 0.12) for k in DNA_KEYS])
        dna = np.clip(prior + rng.normal(0, 0.15, n_dims), 0, 1)
        dna_mat[i] = dna
        year = int(np.clip(rng.normal(2003, 14), 1950, 2023))
        if rng.random() < 0.1:
            year = int(rng.integers(1950, 1980))
        while True:
            pattern = rng.integers(0, 4)
            a, n = rng.choice(_ADJ), rng.choice(_NOUN)
            title = [f"The {a} {n}", f"{a} {n}", f"{n} of the {rng.choice(_NOUN)}", f"A {a} {n}"][pattern]
            if title not in used_titles:
                used_titles.add(title)
                break
        movies.append((mid, f"{title} ({year})", "|".join(genres)))
        top_dims = [DNA_KEYS[j] for j in np.argsort(-dna)[:3] if dna[j] > 0.35]
        phrases = [rng.choice(_DNA_PHRASES[k]) for k in top_dims[:2]]
        overview = f"{_PLOT_OPENERS[arch]} " + (" and ".join(phrases) if phrases else "searches for a way home") + "."
        if len(top_dims) > 2:
            overview += f" The journey unfolds {rng.choice(_DNA_PHRASES[top_dims[2]])}."
        cands = [d for d in directors if director_arch[d] == arch] or directors
        meta[str(mid)] = {
            "overview": overview,
            "runtime": int(max(70, rng.normal(*spec["runtime"]))),
            "director": str(rng.choice(cands)),
            "cast": [str(x) for x in rng.choice(actors, size=4, replace=False)],
            "keywords": sorted({rng.choice(_TAG_VOCAB[k]) for k in top_dims}),
            "original_language": "en",
            "source": "synthetic",
        }

    # users
    tastes = rng.normal(0, 0.9, (n_users, n_dims)) * (rng.random((n_users, n_dims)) < 0.45)
    user_bias = rng.normal(0, 0.35, n_users)
    activity = np.clip(rng.lognormal(3.6, 0.9, n_users), 20, 600).astype(int)
    start_ts = rng.integers(946684800, 1546300800, n_users)  # 2000 .. 2019
    centred_dna = dna_mat - dna_mat.mean(axis=0)
    ratings, tags = [], []
    pop_logit = np.log(popularity)
    for u in range(n_users):
        affinity = centred_dna @ tastes[u]
        logits = pop_logit + 1.4 * affinity
        p = np.exp(logits - logits.max())
        p /= p.sum()
        k = min(activity[u], n_movies - 1)
        chosen = rng.choice(n_movies, size=k, replace=False, p=p)
        raw = 3.45 + user_bias[u] + quality[chosen] + 0.9 * affinity[chosen] + rng.normal(0, 0.55, k)
        stars = np.clip(np.round(raw * 2) / 2, 0.5, 5.0)
        span = int(rng.integers(30, 1400)) * 86400
        ts = np.sort(start_ts[u] + rng.integers(0, span, k))
        for m, r, t in zip(chosen, stars, ts):
            ratings.append((u + 1, int(m) + 1, float(r), int(t)))
            if rng.random() < 0.035:
                top = np.argsort(-dna_mat[m])[:2]
                dim = DNA_KEYS[int(rng.choice(top))]
                tag = rng.choice(_TAG_VOCAB[dim]) if rng.random() > 0.15 else rng.choice(_NOISE_TAGS)
                tags.append((u + 1, int(m) + 1, str(tag), int(t) + 60))

    with open(out_dir / "movies.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["movieId", "title", "genres"])
        w.writerows(movies)
    with open(out_dir / "ratings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        w.writerows(ratings)
    with open(out_dir / "tags.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["userId", "movieId", "tag", "timestamp"])
        w.writerows(tags)
    with open(out_dir / "links.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["movieId", "imdbId", "tmdbId"])
        w.writerows((m[0], "", "") for m in movies)  # no real identifiers: these films do not exist
    (out_dir / "synthetic_metadata.json").write_text(json.dumps(meta, indent=0))
    (out_dir / "DATASET_CARD.json").write_text(json.dumps({
        "name": "cineverse-synthetic",
        "synthetic": True,
        "seed": seed,
        "n_movies": n_movies,
        "n_users": n_users,
        "n_ratings": len(ratings),
        "n_tags": len(tags),
        "description": "Invented films, people and ratings in MovieLens format, for development and tests only.",
    }, indent=2))
    return out_dir
