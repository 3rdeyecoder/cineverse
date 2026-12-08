# CINEVERSE Learning Guide

This guide is written for studying the codebase after it was built. Every chapter ties a concept to the exact file that uses it, so you can read the theory, open the code, change a number in `backend/config/model_config.json`, re-run the pipeline and see what moves.

**How to use it.** Read Part I (the map) once. Then work through the chapters A–P in order; each ends with exercises that use the real code. Part III is a file-by-file guide you can keep open while reading code.

Notation: `u` is a user, `i`/`j` are movies, `r_ui` is a star rating, `n` is a count, `k` is a list length or a number of neighbours, bold letters are vectors/matrices.

---

## Part I — The map

```
MovieLens zip ──► ingest (validate, clean) ──► processed parquet ──► train ──► bundle.joblib ──► FastAPI ──► React
   (raw, read-only)      cineverse_ml/data          data/processed       cineverse_ml/train.py    app/          frontend/
                                                                         │
                                                                         └─► evaluate ──► data/experiments/*.json ──► Research Lab
```

Two worlds that never mix at request time:

| Offline (minutes) | Online (milliseconds) |
|---|---|
| `python -m cineverse_ml.cli ingest/train/evaluate` | `uvicorn app.main:app` |
| Reads 33.8M ratings, fits models, writes artifacts | Loads one artifact, answers HTTP requests |
| Reproducible from `(dataset_version, config)` | Never trains; only scores |

Why separate them? Training ALS on 7M ratings takes ~2 minutes; a web request has a budget of ~100 ms. Precomputing (similar-movie lists, item–item similarities, DNA scores, clusters) moves the expensive work to a place where it does not hurt users. That is Chapter P in one sentence.

---

## Part II — Chapters

### A. Descriptive statistics

**What it does.** Summarises ratings: mean, median, standard deviation, counts, distributions, percentiles.

**Where.**
- `cineverse_ml/data/movielens.py :: rating_statistics` — per-movie `rating_count`, `rating_mean`, `rating_std`.
- `app/services/insights.py :: build_insights` — your average, median, std, share of 4★+ ratings, the rating histogram, per-genre and per-decade means.
- Percentile ranks (`rank(pct=True)`) turn raw values into "top x %" statements used in explanations and collections.

**Concepts.**
- *Mean vs. median.* MovieLens ratings are left-skewed (lots of 4s, few 1s), so the median is often 4.0 while the mean is ~3.5. Report both.
- *Standard deviation* `σ = sqrt(Σ(x−μ)²/n)` — how much someone spreads their ratings. A user with σ = 0.3 barely uses the scale; a 4★ from them means less than a 4★ from someone with σ = 1.2. This is exactly why collaborative filtering *centres* ratings by the user's mean (Chapter H).
- *Percentiles* are robust to outliers and comparable across features with different units, which is why collections are defined with percentiles (`bayes_pct ≥ 0.75`) rather than raw thresholds.

**Assumptions.** Star ratings are treated as interval data (the gap 2→3 equals 4→5). That is convenient and common, but debatable.

**Exercise.** In a Python shell, load `data/processed/<version>/ratings.parquet` and compare the mean and median rating per year of `timestamp`. Did the community get more generous over time?

---

### B. Probability and statistical inference

**What it does.** Decides how much to trust an average computed from few observations.

**Where.** `rating_statistics` and `models/popularity.py :: PopularityModel` — the **Bayesian weighted rating**:

```
WR_i = v_i/(v_i + m) · R_i  +  m/(v_i + m) · C
```

- `R_i` — the movie's mean rating, `v_i` — its number of ratings
- `C` — the global mean rating, the *prior*
- `m` — prior strength, set to the 80th percentile of rating counts (`popularity.min_votes_quantile`)

**Why it exists.** A film with two 5★ ratings has a mean of 5.0, higher than *The Shawshank Redemption*. Ranking by raw mean recommends noise. WR shrinks small samples toward `C`; with `v ≫ m` it approaches the film's own mean.

**How it works (inference view).** This is the posterior mean of a normal–normal model in which the prior is "a typical movie" (mean `C`) and has the weight of `m` pseudo-ratings. Each real rating pulls the estimate toward the observed mean. The test `tests/ml/test_ml.py::test_bayesian_rating_shrinks_small_samples` checks the core property.

**Related inference elsewhere.**
- *Significance shrinkage* in item-kNN (`n_ij/(n_ij+λ)`, Chapter H) is the same idea applied to similarities.
- *Cross-validated* estimates (Chapters F, G) are how we infer out-of-sample performance.
- *Confidence weighting* in DNA (`w = n/(n+3)`) blends observed tag evidence with a model estimate the same way.

**Alternatives.** Wilson score interval lower bound (for like/dislike data), a full hierarchical Bayesian model (PyMC/Stan), empirical-Bayes beta-binomial for binary "liked" rates.

**Exercise.** Change `min_votes_quantile` from 0.8 to 0.5, retrain, and watch "Acclaimed by the Community" pick up films with fewer ratings.

---

### C. Exploratory data analysis

**What it does.** Understands the data before modelling: sizes, sparsity, skew, missingness, time range.

**Where.** `movielens.py :: validate` computes and stores in `lineage.json`:
- 86,537 movies, 330,975 users, 33,832,162 ratings, 2,328,315 tag applications (for the provided `ml-latest`)
- **density** `= ratings / (users × movies) ≈ 0.12 %` → 99.88 % of the matrix is empty
- time range of ratings, number of titles without a year (620)

Key findings that shaped the design:
1. **Long tail.** Most movies have very few ratings; only 23,426 have ≥ 20. Below that, averages, similarities and DNA are unreliable, hence `catalog.min_ratings = 20` (documented limitation).
2. **Sparse tags.** Community tags cover a minority of films → the tag genome and a classifier are needed for DNA (Chapter G).
3. **Popularity bias.** A few films receive a huge share of ratings → evaluation must report coverage and novelty, not just accuracy (Chapter N).
4. **No plots or posters in MovieLens.** Text features rely on tags/genome until TMDB enrichment runs.

**Exercise.** Plot `log10(rating_count)` as a histogram. Then plot ratings per user. Both are heavy-tailed: why does that matter for user-based vs item-based CF?

---

### D. Feature engineering

**Where.** `cineverse_ml/features/pipeline.py :: build_features` (header docstring lists every rule).

| Raw | Feature | Technique |
|---|---|---|
| `genres` "Action\|Sci-Fi" | 19-dim multi-hot, L2-normalised | categorical encoding |
| community tags + TMDB keywords | phrase TF-IDF (each tag is one token) | text vectorisation |
| tag genome (1,128 relevances) | centred, L2-normalised dense vector | numeric, already "learned" |
| overview (TMDB) | word 1–2-gram TF-IDF | text vectorisation |
| director, cast | person TF-IDF (`dir::Name`, `cast::Name`) | categorical with IDF weighting |
| title+genres+tags+genome top tags+plot | 128-dim LSA embedding | dimensionality reduction (Chapter L) |
| year, runtime, log(1+count) | z-scored + `*_missing` indicator | normalisation + missing indicators |

**Missing values.** Three strategies, each chosen deliberately:
1. *Availability masks* — a movie with no plot gets a zero plot vector **and** `available["plot"] = False`. The similarity model renormalises weights over views available for both films, so "unknown" is never treated as "different".
2. *Median imputation + indicator* for numeric columns, so a model can learn that "runtime unknown" is itself informative.
3. *Leave missing* in the database and UI (`runtime: null` → no runtime shown). Never invent values.

**Why L2 normalisation?** With unit vectors the dot product **is** cosine similarity, so similarity search becomes a matrix multiplication.

**Why sublinear TF?** `tf → 1 + log(tf)`: the tenth "atmospheric" tag says less than the first.

**Feature weighting** lives in `content_similarity.weights` (Chapter H).

**Exercise.** Set the `genre` weight to 0 and `genome` to 0.6; retrain and compare `/movies/{id}/similar` for a comedy. Which list do you prefer and why?

---

### E. Linear algebra for machine learning

You will see four operations everywhere:

1. **Dot product / cosine.** `cos(a,b) = a·b / (‖a‖‖b‖)`. With normalised rows, `S = X Xᵀ` gives all pairwise similarities.
2. **Sparse matrices (CSR).** `models/interactions.py`. A 60,000 × 23,426 rating matrix has 1.4 billion cells but only 7.1M non-zeros. CSR stores `data`, `indices`, `indptr` — memory ∝ non-zeros. Row slicing (`R[u]`) is O(nnz of the row).
3. **Matrix factorisation.** `R ≈ X Yᵀ`, with `X` users × f and `Y` items × f (`models/als.py`). Each row of `Y` is a 48-number "taste coordinate" for a movie.
4. **Solving linear systems.** ALS updates each user with `x_u = (YᵀY + Yᵀ(C_u−I)Y + λI)⁻¹ Yᵀ C_u p_u`. We call `np.linalg.solve` (never invert explicitly; it is slower and less stable).

**Trick worth understanding.** In ALS, `YᵀY` is the same for every user, so it is computed once per sweep. The per-user correction only involves the items that user rated. That turns an impossible O(users × items × f²) into O(nnz × f² + users × f³).

**Another trick.** The ALS loss over *all* cells, `Σ (x_u·y_i)²` for unobserved cells, is computed with `trace((XᵀX)(YᵀY))` instead of materialising the full matrix (`ImplicitALS._loss`). The first version of this code computed the observed part naïvely and was killed for using 6 GB of RAM; it is now chunked. That is a real lesson about memory in numerical code.

**Exercise.** Verify numerically that `np.trace((X.T@X)@(Y.T@Y)) == ((X@Y.T)**2).sum()` for small random matrices.

---

### F. Regression

**Where.** `train.py :: quality_regression` — ridge regression predicting a movie's Bayesian rating from genres, DNA scores and year/runtime.

**Why it exists.** A newly added movie has no ratings, so no popularity score. The regression gives a *prior* for its quality from content alone (cold-start for new items). It is not used to judge existing films.

**How it works.** Ridge minimises `‖y − Xw‖² + α‖w‖²`. The L2 penalty shrinks coefficients, which stabilises the fit when features are correlated (e.g. "Sci-Fi" and "Mind-Bending").

**Evaluation.** 5-fold cross-validated RMSE versus a baseline that always predicts the mean. Recorded in the model card (`quality_regression`): for `ml-latest`, CV RMSE ≈ 0.21 vs 0.35 for the baseline, R² ≈ 0.64. The top coefficients are stored too. Read them: they show which genres and traits the *MovieLens audience* rates highly, which is not the same as which films are good.

**Alternatives.** Gradient-boosted trees (non-linear interactions), Lasso (sparse coefficients), predicting the mean rating with sample weights.

**Exercise.** Remove the DNA features from `quality_regression` and compare CV R².

---

### G. Classification

**Where.** `dna/scoring.py :: estimate_dna`. One logistic-regression classifier per DNA trait.

**Why.** Tag-genome evidence exists for 16,376 of the 23,426 modelled films. The other ~7,000 still need DNA. Labels come from films that *do* have evidence (genome ≥ 0.6 → positive, ≤ 0.25 → negative); features are things every film has (genres, ALS item factors, year).

**How it works.** Logistic regression models `P(y=1|x) = σ(wᵀx + b)` and is trained by maximising log-likelihood. `class_weight="balanced"` compensates for traits that are rare. Features are standardised first (`StandardScaler`), which matters for regularisation.

**Evaluation.** Stratified 5-fold cross-validated **ROC-AUC**: the probability that a random positive scores above a random negative (0.5 = chance, 1.0 = perfect). For `ml-latest`, AUCs range from ~0.92 (Mind-Bending) to ~0.97 (Fast-Paced). They are visible in the UI under *Movie DNA → How traits are measured*.

**Honesty mechanism.** Every DNA score carries provenance (`observed`, `estimated`, `none`). The UI draws estimated scores with striped bars, and explanations say "estimated from similar films".

**Alternatives.** Gradient boosting, a multi-label neural network, label propagation over the similarity graph.

**Case study: when a classifier should *not* be used (`dna/themes.py`).** Themes such as *Black cinema* use the same idea, but the classifier failed in instructive ways, found while debugging the search "black film 90s old comedy":
1. At a 0.5 threshold it labelled *Billy Madison* and *Tommy Boy* as Black cinema: it had learned "90s comedy audience", not the theme. Fix: choose the threshold from cross-validated **precision** (≥ 85 %), not accuracy; for Black cinema no threshold reached it, so the model refuses to guess.
2. For themes that did pass CV (zombies, LGBTQ+, high school), applying the model to the whole catalogue labelled thousands of films, half the catalogue for LGBTQ+. The training rows (well-tagged films) are not representative of the rest: **distribution shift**. CV precision does not transfer to a different population. A sanity check rejects any model that would label more new films than half the films with real evidence.
3. Raw tag counts were noisy: one "african american" tag among thousands on *Pulp Fiction* counted as evidence. Evidence is now relative: it must also be ≥ 0.5 % of a film's tag applications.

The general lesson: a high ROC-AUC on a convenient sample says little about predictions on a population that sample does not represent. Measure what you actually deploy.

**Exercise.** Add `features.semantic` to `clf_X` in `train.py` and compare the AUCs in the model card.

---

### H. Similarity metrics

**Where.** `models/content.py`, `models/knn.py`, `models/search.py`.

| Metric | Formula | Used for |
|---|---|---|
| Cosine | `a·b/‖a‖‖b‖` | every content view, semantic search, MMR |
| Adjusted cosine | cosine after subtracting each **user's** mean | item-based CF |
| Pearson (centred cosine) | cosine after subtracting each vector's mean | user-based CF |
| Jaccard-like overlap | `|A∩B|/|A|` | genre match in search |
| Shrunk similarity | `sim · n/(n+λ)` | down-weights similarities with little support |

**Weighted content similarity** (`ContentModel.combine`):

```
sim(a,b) = [Σ_c w_c·a_c(a)·a_c(b)·cos_c(a,b) / Σ_c w_c·a_c(a)·a_c(b)] · sqrt(Σ_c w_c·a_c(a)·a_c(b) / Σ_c w_c)
```

where `a_c(x)` is 1 if movie `x` has data for view `c`. Default weights: genome 0.30, genre 0.15, semantic 0.15, tags 0.10, plot 0.10, DNA 0.10, people 0.10.

**Not a quality measure.** Similarity says two films share recorded characteristics. The API returns this note with every similar-movies response.

**Exercise.** Open `/api/v1/movies/{a}/compare/{b}` for two films you know. Which component dominates? Does it match your intuition?

---

### I. Recommendation systems

Five families, all implemented, all compared in the Research Lab.

1. **Popularity** (`models/popularity.py`). Same list for everyone. The bar every other model must clear.
2. **Content-based** (`ContentModel.score_profile`). `score_j = Σ_{liked i} w_i·sim(i,j) / Σ w_i − 0.5·mean sim to disliked`. Works for new movies; can't surprise you.
3. **Neighbourhood CF** (`models/knn.py`). Item-based: "people who rated *X* highly also rated *Y* highly". Top-50 neighbours per item are precomputed offline (Sarwar et al. 2001). User-based is computed at request time against the training population.
4. **Matrix factorisation** (`models/als.py`). Implicit-feedback ALS (Hu, Koren & Volinsky 2008), adapted to stars: preference `p = 1` if `r > 2.5`, confidence `c = 1 + α|r − 2.5|/2.5`. New app users are **folded in** with one closed-form solve, so CINEVERSE accounts benefit without retraining.
5. **Hybrid** (`models/hybrid.py`) — what the app serves:
   - Normalise each signal over a candidate pool to [0, 1].
   - Weighted sum; collaborative weights × `n/(n+τ)` (τ = 8) so they grow with your rating count; popularity fades as CF grows.
   - **MMR re-ranking** `λ·score − (1−λ)·max_sim_to_already_picked` (λ = 0.82) for diversity.
   - Explanations from the strongest contributing signal, with *evidence* (the specific film you rated that made the difference).

**Cold start** (`HybridRecommender.mode`): `cold_start_popular` → `cold_start_genres` → `warming_up` (< 5 ratings) → `personalized`. New movies have content and DNA, so they can appear before anyone rates them.

**Assumptions.** Past ratings predict future taste; MovieLens raters resemble CINEVERSE users; a rating ≥ 4 means "liked".

**Exercise.** In `model_config.json`, set `hybrid.mmr_lambda` to 1.0 (no diversity) and compare *intra-list diversity* in a new experiment (`--models hybrid,hybrid_no_mmr`).

---

### J. Natural language processing

**Where.** `features/text.py`, `models/search.py`.

**Pipeline.**
1. **Cleaning** (`clean_text`): Unicode normalisation (NFKD → ASCII), lower-casing, "science fiction"/"sci-fi" → "scifi", whitespace collapse.
2. **Tokenisation** (`tokenize`): regex word tokens (keeps "mind-bending"), English stop words plus domain stop words ("movie", "recommend").
3. **TF-IDF**: `tfidf(t,d) = (1+log tf) · log((1+N)/(1+df)) + 1`, then L2 normalisation.
4. **Embedding**: LSA (TF-IDF → Truncated SVD, 128 dims) by default; sentence-transformers optional (config switch). The *same* fitted embedder encodes queries, which is essential: query and document vectors must live in the same space.
5. **Parsing** (`SearchEngine.parse`): reference titles ("like Gone Girl" → fuzzy title match with `difflib`), genres (synonym table), DNA traits (query vocabulary in `dna/lexicon.py`), **negation** ("minimal action" → Fast-Paced −0.8), eras ("last decade", "90s", "before 2000"), hidden-gem intent, runtime words.
6. **Scoring**: semantic + lexical + genre + DNA + reference-film similarity + quality (+ your taste when signed in), each normalised and weighted (`search.weights`).
7. **Refinements** add weight to DNA traits or change the quality/era/runtime signals; they change the actual ranking (tested in `test_search_refinements_change_ranking`).

**Transparency.** The API returns `interpretation`, including `unmatched_terms`: words that were matched by meaning only. The UI shows them.

**Known weakness and its fix.** Short documents ("Pixels. Sci-Fi") matched single query words too perfectly. Text scores are now multiplied by a *text-richness confidence* `clip(sqrt(n_text/30), 0.25, 1)`. That is a typical information-retrieval length-normalisation problem.

**Limitation.** LSA is trained on this catalogue only, so it knows "tearjerker" ≈ "sad" only if films share those tags. A transformer embedding understands paraphrase better; you can switch on your Mac.

**Exercise.** Search "something that messes with your head". Look at `interpretation.traits`. Then add "messes with your head" to `mind_bending.query_terms` if it is missing and try again.

---

### K. Clustering

**Where.** `dna/clustering.py`.

- **Input**: `[genre | DNA | semantic embedding | ALS item factors]`, each block standardised and scaled by `1/sqrt(width)` so the 128-dim embedding does not drown the 19 genres.
- **PCA** to 20 dimensions (denoising + speed).
- **K-means** for k = 6…16; choose k by the best **silhouette** score.
- **Agglomerative (Ward)** at the same k on a 4,000-film sample (Ward needs O(n²) memory).
- **Metrics**: silhouette (−1…1, higher is better: how much closer a point is to its own cluster than to the next), Davies–Bouldin (≥ 0, lower is better: average ratio of within-cluster spread to between-cluster distance), cluster sizes.

**Honest reading of the result.** On `ml-latest` the best K-means silhouette is ≈ 0.16 (k = 13), and Ward on a sample scores ≈ 0.08. That is low. Films form a *continuum* of taste, not separate islands. CINEVERSE therefore calls clusters "families" or "neighbourhoods", generates labels from what is over-represented (lift of genres, DNA and tags versus the catalogue), and says so in the UI.

**Alternatives.** Gaussian mixtures (soft membership), HDBSCAN (finds noise and variable-density clusters), spectral clustering on the similarity graph, community detection (Louvain) on the kNN graph.

**Exercise.** Change `k_min/k_max` to 20–30 and compare silhouette in the model card. More clusters are not automatically better.

---

### L. Dimensionality reduction

**Where.** LSA in `features/text.py`; PCA in `dna/clustering.py`; matrix factorisation in `models/als.py` is also dimensionality reduction.

- **PCA** finds orthogonal directions of maximum variance (eigenvectors of the covariance matrix, computed via SVD). The UI's 2-D map is PC1 vs PC2; the explained-variance ratios are printed on the chart so you can see how much is lost (most of it).
- **Truncated SVD / LSA** factorises the sparse TF-IDF matrix `X ≈ U Σ Vᵀ` without centring (which would destroy sparsity). Words that co-occur end up near each other in the 128-dim space. `lsa_explained_variance` in the model card tells you how much TF-IDF variance the embedding keeps.
- **UMAP / t-SNE** (optional, not installed) produce prettier 2-D maps but distort global distances; PCA is linear and honest about what it keeps.

**Exercise.** Change `text.lsa_components` from 128 to 32 and compare search results for a complex query.

---

### M. Neural networks

**Where.** `models/ncf.py` — NeuMF (He et al. 2017).

- **Embeddings**: a user ID and an item ID each map to learned vectors (`nn.Embedding`).
- **GMF branch**: element-wise product `p_u ⊙ q_i` (a neural generalisation of matrix factorisation).
- **MLP branch**: `[p'_u ; q'_i] → Linear → ReLU → Dropout → …` learns non-linear interactions.
- **Output**: a linear layer over both branches, trained with **binary cross-entropy** on positives (rating ≥ 4) and 4 sampled negatives per positive, refreshed each epoch.
- **Optimiser**: Adam with L2 weight decay. **Regularisation**: dropout + weight decay. **Validation**: each user's latest positive is held out; NDCG@10 against 99 sampled negatives. **Early stopping**: patience 3. **Checkpoints**: best weights saved to `data/artifacts/ncf/<tag>/ncf_best.pt` and reloaded (tested in `test_ncf_trains_and_checkpoints`).

**Retained only if it earns it.** NCF is evaluated against the simpler baselines on the same split. It is *not* used for serving: it cannot fold in brand-new users without retraining, and in the recorded experiment it does not beat the simpler models (see README > Results). That is the expected outcome on MovieLens (Rendle et al. 2020, "Neural Collaborative Filtering vs. Matrix Factorization Revisited").

**Exercise.** Increase `ncf.embedding_dim` to 64 and `max_epochs` to 30. Does validation NDCG keep rising while test NDCG does not? That gap is overfitting to the sampled-negative protocol.

---

### N. Model evaluation

**Where.** `evaluation/runner.py`, `evaluation/metrics.py`.

**Split.** `global_temporal`: one cut-off time at the 80th percentile of rating timestamps. Train strictly before, test after. No model can see the future. `per_user_temporal` is also available.

**Protocol.** Same 20,000-user population for every model; ≤ 1,500 evaluation users with ≥ 5 training ratings and ≥ 1 relevant (≥ 4★) test rating; training items excluded from candidates; K = 10.

**Metrics** (formulas at the top of `metrics.py`):
- Precision@K, Recall@K — hits over K, hits over relevant
- NDCG@K — rewards hits near the top (log discount)
- MAP@K — average of precision at each hit
- Coverage — share of the catalogue that gets recommended to anyone
- Intra-list diversity — 1 − mean pairwise cosine in a list
- Novelty — mean `−log2 p(i)`: rarer films carry more bits
- Serendipity — relevant **and** not in the popularity baseline's list for that user

**Reproducibility.** Every run writes model version, dataset version, full config + hash, split, date, Python version and every metric to `data/experiments/<id>.json`. `test_evaluation_is_reproducible` runs an experiment twice and asserts identical metrics.

**Limitations (printed in the Research Lab too).**
- Unrated ≠ disliked, so precision is a lower bound.
- MovieLens users choose what to rate: test sets are biased toward popular films, which flatters popularity-heavy models.
- Offline accuracy ≠ user satisfaction; diversity and serendipity trade off against accuracy.
- The tag genome is a single snapshot built from all data and may leak post-cut-off information into content features.
- Our eval catalogue is restricted by the same ≥ 20-ratings rule computed on the training split only.

**Exercise.** Run `python -m cineverse_ml.cli evaluate --split per_user_temporal --tag per-user` and compare it with the global split. Which models gain and why?

---

### O. Explainable AI

CINEVERSE explains by **construction**, not by post-hoc approximation:

1. **Decomposable scores.** Search and hybrid scores are weighted sums, so each signal's contribution is exact. `breakdown` is returned for every item and drawn as the coloured bar under each result.
2. **Evidence-backed reasons.** Content reasons name the film you rated (`evidence_index` = argmax of similarity × weight). Item-CF reasons name the co-liked film with the largest contribution. Tests assert that every cited film is one the user actually rated.
3. **Pairwise explanations.** `explain_pair` lists shared genres, shared tag-genome themes (meta tags such as "bd-video" or "boring" are filtered out), shared DNA traits, same director/cast, and per-feature similarities.
4. **Provenance.** DNA scores say whether they are observed or estimated. Collections print their rule. Search shows what it understood and what it did not.
5. **Model cards.** `/research/model-card` and the Research Lab show training data, losses, AUCs and clustering quality.

**What is *not* claimed.** We never say "you will love this". We say which data made the model rank it. ALS reasons are deliberately generic ("fits the taste pattern from your N ratings") because latent factors are not human-interpretable.

**Alternatives.** SHAP/LIME (post-hoc local explanations), counterfactual explanations ("if you hadn't rated X…"), attention weights in neural models (weak as explanations).

---

### P. Production machine learning

- **Offline/online separation**: `cineverse_ml` trains; `app/` serves (`services/model_store.py` loads one bundle at startup).
- **Versioning**: dataset version = hash of raw files (+ metadata hash); model version = timestamp + config hash; both recorded in `model_versions` and on every `recommendation_history` row.
- **Lineage**: `data/processed/<version>/lineage.json` records source-file SHA-256s, validation report and processing steps. Raw files are extracted read-only and never overwritten.
- **Config-as-code**: `config/model_config.json`. Ranking weights (`search`, `hybrid`) are hot-reloadable at API start without retraining (`apply_online_config`); learned parameters are not.
- **Precomputation**: similar-movie lists (top 30), item–item neighbours (top 50), DNA, clusters, collections.
- **Memory awareness**: narrow dtypes when reading 33M ratings (~0.5 GB), block-wise similarity computation, chunked loss computation, user sampling for training on an 8 GB machine.
- **Monitoring hooks**: structured JSON logs with request IDs and latencies; `/health` and `/health/ready` (DB + model).
- **Retraining loop**: CINEVERSE users' ratings live in PostgreSQL. A natural next step (see README > Future work) is to export them into the training set on a schedule, which the `ratings_override` parameter of `train()` already supports.

---

## Part III — File-by-file codebase guide

### backend/cineverse_ml (offline ML)

| File | What it contains |
|---|---|
| `config.py` | Data directory layout (`raw/processed/artifacts/experiments`), config loading, config hashing. |
| `cli.py` | `ingest`, `synthetic`, `enrich-tmdb`, `train`, `evaluate`, `validate` commands. |
| `data/movielens.py` | Acquire zip (read-only raw), validate, clean (titles, years, genres, tags, genome), Bayesian stats, write processed parquet + lineage. |
| `data/tmdb.py` | TMDB client: bearer auth from env, token-bucket rate limit, 429 backoff, raw-response cache, field mapping, attribution string. |
| `data/synthetic.py` | Clearly labelled synthetic dataset in MovieLens format for tests (latent-factor generator). |
| `dna/lexicon.py` | The 9 DNA dimensions, their tag and query vocabularies, genre synonyms. |
| `dna/scoring.py` | Observed DNA (tags/genome), per-trait logistic-regression estimates with CV ROC-AUC, provenance. |
| `dna/clustering.py` | PCA + K-means sweep + Ward comparison, metrics, auto-generated cluster descriptions. |
| `dna/collections.py` | The ten discovery collections as explicit rules. |
| `features/text.py` | Cleaning, tokenisation, TF-IDF factories, LSA and sentence-transformer embedders. |
| `features/pipeline.py` | All movie feature views, availability masks, numeric normalisation, genome matrix. |
| `models/interactions.py` | Sparse user × item rating and timestamp matrices. |
| `models/popularity.py` | Bayesian popularity baseline; item probabilities for novelty. |
| `models/knn.py` | Item-based (precomputed, shrunk, adjusted cosine) and user-based CF. |
| `models/als.py` | Implicit-feedback ALS with loss tracking and fold-in. |
| `models/content.py` | Weighted multi-view similarity, neighbour index, pair explanations, content profile scoring. |
| `models/hybrid.py` | `UserProfile`, cold-start modes, signal blending, MMR, explanations. |
| `models/search.py` | Query parser, multi-signal ranking, refinements, interpretation, explanations. |
| `models/ncf.py` | NeuMF in PyTorch with negative sampling, early stopping, checkpoints. |
| `evaluation/metrics.py` | Ranking and beyond-accuracy metrics. |
| `evaluation/runner.py` | Temporal splits, reproducible experiment runner and records. |
| `train.py` | End-to-end training into a `ModelBundle`; save/load; online config overrides. |

### backend/app (online API)

| File | What it contains |
|---|---|
| `main.py` | App factory, CORS, middleware, error handlers, `/health`, `/meta`, router registration under `/api/v1`. |
| `core/config.py` | Typed settings from environment; production safety checks. |
| `core/security.py` | Argon2id hashing, JWT access tokens, opaque refresh/reset tokens (hash-only storage). |
| `core/observability.py` | JSON logging, request IDs, security headers, sliding-window rate limiter. |
| `db/models.py` | All tables, constraints and indexes. |
| `db/session.py` | Engine and session factory. |
| `api/deps.py` | DB session, current/optional user, model-ready dependencies. |
| `api/v1/auth.py` | Register, login, refresh rotation with reuse detection, logout, password reset, change password. |
| `api/v1/users.py` | Profile, preferences, data export, clear history, account deletion. |
| `api/v1/movies.py` | Catalogue search, featured, detail, similar, compare, "why", ratings and interactions. |
| `api/v1/discover.py` | Natural-language search, collections, recommendations, onboarding, watchlist. |
| `api/v1/dna.py` | Graph, dimensions, clusters, map, insights, research endpoints. |
| `services/model_store.py` | Loads/holds the bundle; DNA helpers. |
| `services/catalog.py` | Movie card/detail serialisation; TMDB image URLs. |
| `services/profiles.py` | Builds a `UserProfile` from a user's DB rows. |
| `services/insights.py` | Personal analytics with minimum-data rules. |
| `alembic/versions/0001_initial_schema.py` | The schema migration. |
| `scripts/load_catalog.py` | Upserts the modelled catalogue into PostgreSQL; registers model versions and experiments. |

### frontend/src

| File | What it contains |
|---|---|
| `main.tsx`, `App.tsx` | Providers (Query, Router, Auth, Toasts) and routes; chart-heavy pages are code-split. |
| `lib/api.ts` | Fetch wrapper: in-memory access token, automatic refresh on 401, typed errors. |
| `lib/auth.tsx` | Session restore from the refresh cookie, login/register/logout. |
| `lib/queries.ts` | All TanStack Query hooks and mutations; cache invalidation rules. |
| `lib/dna.ts`, `lib/types.ts` | DNA colours/labels, seeded RNG for procedural art, API types. |
| `components/Layout.tsx` | Desktop rail + mobile tab bar, data-mode banner, attribution footer. |
| `components/dna.tsx` | DNA spectrum, labelled DNA chart, procedural movie art. |
| `components/movies.tsx` | Poster, movie card, scrolling reel, score breakdown bar, grid. |
| `components/ui.tsx` | Skeletons, empty/error states, toasts, accessible modal, keyboard-operable star rating, segmented control. |
| `pages/*.tsx` | Discover, MovieDetail, MovieDna (graph, families, trait model cards), ForYou (with onboarding), Collections, Insights, Research Lab, Account pages (auth, watchlist, profile). |
| `test/*`, `e2e/*` | Vitest component tests and the Playwright core-journey test. |

---

## Part IV — Suggested study path (two weeks)

1. Days 1–2: Chapters A–C. Load the parquet files in a notebook and reproduce the numbers in `lineage.json`.
2. Days 3–4: D, E, H. Step through `ContentModel.similarity_rows` for one movie in a debugger.
3. Days 5–7: I. Re-implement item-kNN scoring for one user by hand and compare with `ItemKNN.score_profile`.
4. Day 8: B, F, G. Read the model card; change one hyperparameter at a time.
5. Days 9–10: J. Trace a query through `SearchEngine.parse` and `search`.
6. Day 11: K, L. Re-run clustering with different k; inspect families in the UI.
7. Day 12: M. Train NCF with a different embedding size; read the training curve in the Research Lab.
8. Days 13–14: N, O, P. Run your own experiment with a tag and compare it against the baseline record.
