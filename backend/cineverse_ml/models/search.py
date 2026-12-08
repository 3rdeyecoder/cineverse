"""Natural-language discovery (LEARNING_GUIDE chapter J).

    query -> normalise -> parse (genres, DNA traits, negations, reference titles, era,
             runtime, mainstream-ness) -> embed -> score every movie on several signals
          -> apply refinements -> rank -> explain

The parser is deliberately transparent: the API returns an `interpretation` object so
the UI can show exactly what was understood and which words were not mapped to anything.
Subjective words are only mapped to DNA dimensions, which are themselves grounded in
viewer tags - the engine never pretends to know that a film is "emotional" from nothing.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.preprocessing import normalize

from cineverse_ml.dna.lexicon import DNA_BY_KEY, DNA_DIMENSIONS, DNA_KEYS, GENRE_SYNONYMS
from cineverse_ml.dna.themes import THEME_BY_KEY, match_query_themes
from cineverse_ml.features.text import clean_text, tokenize

REFINEMENTS = {
    "more_emotional": "More emotional",
    "more_suspenseful": "More suspenseful",
    "less_mainstream": "Less mainstream",
    "more_challenging": "More intellectually challenging",
    "faster_paced": "Faster paced",
    "more_visual": "More visually distinctive",
    "older": "Older movies",
    "shorter": "Shorter runtime",
}
_REFINE_DNA = {"more_emotional": {"emotional": 1.0}, "more_suspenseful": {"suspense": 1.0},
               "more_challenging": {"cerebral": 1.0, "mind_bending": 0.6}, "faster_paced": {"kinetic": 1.0},
               "more_visual": {"visual": 1.0}}
_NEG_RE = re.compile(r"\b(no|not|without|minimal|less|little|low on|avoid|nothing)\s+(?:too\s+|much\s+|very\s+)?$")
_REF_RE = re.compile(r"\b(?:like|similar to|such as|in the vein of|reminds me of|along the lines of|same vibe as)\s+"
                     r"(.+?)(?=,|\.|;|\bbut\b|\bwith\b|\bexcept\b|\bthat\b|\bwhich\b|\band\b|$)")
_GEM = ("hidden gem", "underrated", "lesser known", "lesser-known", "obscure", "not mainstream", "under the radar",
        "overlooked", "less mainstream", "indie")
_MAINSTREAM = ("blockbuster", "popular", "mainstream", "crowd pleaser", "crowd-pleaser", "everyone has seen")


@dataclass
class ParsedQuery:
    raw: str
    text: str
    genres: list[str] = field(default_factory=list)
    excluded_genres: list[str] = field(default_factory=list)
    dna: dict[str, float] = field(default_factory=dict)
    themes: dict[str, float] = field(default_factory=dict)
    theme_phrases: list[str] = field(default_factory=list)
    references: list[int] = field(default_factory=list)
    reference_phrases: list[str] = field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    hidden_gem: bool = False
    mainstream: bool = False
    runtime_max: int | None = None
    runtime_min: int | None = None
    matched_terms: list[str] = field(default_factory=list)
    unmatched_terms: list[str] = field(default_factory=list)


def _negated(text: str, start: int) -> bool:
    return bool(_NEG_RE.search(text[max(0, start - 22):start]))


class SearchEngine:
    def __init__(self, features, content, dna_scores, dna_provenance, bayes, counts, years, runtimes, titles,
                 genre_sets, cfg: dict, themes=None, content_only=None, formats=None):
        self.f, self.content = features, content
        self.themes = themes
        self.standup = (formats or {}).get("standup")
        if self.standup is None:
            self.standup = np.zeros(len(bayes), np.float32)
        self.content_only = np.asarray(content_only, dtype=bool) if content_only is not None else np.zeros(len(bayes), bool)
        self.dna, self.prov = dna_scores, dna_provenance
        self.bayes, self.counts = bayes, counts
        self.bayes_pct = np.argsort(np.argsort(bayes)) / max(1, len(bayes) - 1)
        self.pop_pct = np.argsort(np.argsort(counts)) / max(1, len(counts) - 1)
        self.years = years.astype(float)
        self.runtimes = runtimes.astype(float)
        self.titles = titles
        self.genre_sets = genre_sets
        self.cfg = cfg["search"]
        self.catalog_year = int(np.nanmax(self.years)) if np.isfinite(self.years).any() else 2024
        # Short documents ("Title. Sci-Fi") match single query words too perfectly; scale text
        # signals by how much descriptive text a movie actually has.
        n_text = np.array([len(t) + len(g) for t, g in zip(features.tag_lists, features.genome_top or
                                                            [[] for _ in features.tag_lists])], dtype=float)
        if features.available["plot"].any():
            n_text += 25 * features.available["plot"]
        self.text_conf = np.clip(np.sqrt(n_text / 30.0), 0.25, 1.0)
        self._title_norm = [clean_text(t) for t in titles]
        self._title_lookup: dict[str, list[int]] = {}
        for i, t in enumerate(self._title_norm):
            self._title_lookup.setdefault(t, []).append(i)

    # ------------------------------------------------------------------ parsing
    def _match_title(self, phrase: str) -> int | None:
        p = clean_text(phrase).strip(" '\"")
        p = re.sub(r"^(the movie|the film|movies like|films like)\s+", "", p)
        if len(p) < 2:
            return None
        cands = self._title_lookup.get(p) or self._title_lookup.get(f"the {p}")
        if not cands:
            close = difflib.get_close_matches(p, self._title_lookup.keys(), n=3, cutoff=0.86)
            cands = [i for c in close for i in self._title_lookup[c]]
        if not cands:
            starts = [i for i, t in enumerate(self._title_norm) if len(p) >= 5 and t.startswith(p + " ")]
            cands = starts
        if not cands:
            return None
        return int(max(cands, key=lambda i: self.counts[i]))

    def parse(self, query: str) -> ParsedQuery:
        text = clean_text(query)
        # "emotionally intense" is about feeling, not suspense
        text = re.sub(r"\bemotionally (intense|powerful|heavy|charged)\b", "emotional", text)
        pq = ParsedQuery(raw=query, text=text)
        used_spans: list[tuple[int, int]] = []

        for m in _REF_RE.finditer(text):
            phrase = m.group(1).strip()
            idx = self._match_title(phrase)
            if idx is not None and idx not in pq.references:
                pq.references.append(idx)
                pq.reference_phrases.append(self.titles[idx])
                used_spans.append(m.span(1))

        lowered = " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\-' ]", " ", text)).strip() + " "
        if self.themes is not None:
            for key, phrase, start in match_query_themes(lowered.strip()):
                pq.themes[key] = -0.8 if _negated(lowered, start + 1) else 1.0
                pq.theme_phrases.append(phrase)
                pq.matched_terms.append(phrase)
        for genre, syns in GENRE_SYNONYMS.items():
            for s in sorted(syns, key=len, reverse=True):
                s_norm = clean_text(s)
                pos = lowered.find(f" {s_norm} ")
                if pos >= 0:
                    (pq.excluded_genres if _negated(lowered, pos + 1) else pq.genres).append(genre)
                    pq.matched_terms.append(s_norm)
                    break
        for dim in DNA_DIMENSIONS:
            for term in sorted(set(dim.query_terms) | {dim.label.lower()}, key=len, reverse=True):
                t = clean_text(term)
                pos = lowered.find(f" {t}")
                if pos >= 0 and (lowered[pos + 1 + len(t):pos + 2 + len(t)] in (" ", "", "l", "y")):
                    if dim.key not in pq.dna:
                        pq.dna[dim.key] = -0.8 if _negated(lowered, pos + 1) else 1.0
                    pq.matched_terms.append(t)
        if any(g in text for g in _GEM):
            pq.hidden_gem = True
            pq.matched_terms.append("hidden gem")
        if any(g in text for g in _MAINSTREAM) and not pq.hidden_gem:
            pq.mainstream = True
        if "Romance" in pq.genres and "romantic" not in pq.dna:
            pq.dna["romantic"] = 0.6
        if "Comedy" in pq.genres and "funny" not in pq.dna:
            pq.dna["funny"] = 0.5

        now = self.catalog_year
        if m := re.search(r"\b(?:last|past) (decade|ten years|10 years)\b", text):
            pq.year_min = now - 10
        elif m := re.search(r"\b(?:last|past) (\d{1,2}|five|few) years\b", text):
            n = {"five": 5, "few": 4}.get(m.group(1)) or int(m.group(1))
            pq.year_min = now - n
        if m := re.search(r"\b(?:19|20)?(\d)0s\b", text):
            d = int(m.group(1))
            century = 2000 if d <= 2 and re.search(r"\b20\d0s\b", text) else 1900
            start = century + d * 10
            pq.year_min, pq.year_max = start, start + 9
        if m := re.search(r"\b(?:before|pre|older than)\s+((?:19|20)\d\d)\b", text):
            pq.year_max = int(m.group(1)) - 1
        if m := re.search(r"\b(?:after|since|post)\s+((?:19|20)\d\d)\b", text):
            pq.year_min = int(m.group(1)) + 1
        if re.search(r"\b(recent|new|newer|latest|modern)\b", text) and pq.year_min is None:
            pq.year_min = now - 6
        if re.search(r"\b(classic|old school|vintage|golden age)\b", text) and pq.year_max is None:
            pq.year_max = 1979
        if re.search(r"\b(short|shorter|quick|under (?:2|two) hours|not too long)\b", text):
            pq.runtime_max = 105
        if re.search(r"\b(long|epic|sprawling|over (?:2|two) hours)\b", text) and not pq.runtime_max:
            pq.runtime_min = 140

        covered = set()
        for s, e in used_spans:
            covered.update(tokenize(text[s:e]))
        for t in pq.matched_terms:
            covered.update(tokenize(t))
        era_words = {"old", "older", "classic", "classics", "recent", "new", "newer", "modern", "vintage", "decade",
                     "short", "shorter", "long", "years", "year", "last", "past"}
        content_toks = [t for t in tokenize(text) if not t.isdigit() and len(t) > 2 and t not in era_words
                        and not re.fullmatch(r"(?:19|20)?\d0s", t)]
        pq.unmatched_terms = sorted({t for t in content_toks if t not in covered})[:20]
        pq.genres = list(dict.fromkeys(pq.genres))
        return pq

    # ------------------------------------------------------------------ scoring
    def search(self, query: str, refinements: list[str] | None = None, k: int = 20,
               personal: np.ndarray | None = None, exclude: set[int] | None = None) -> dict:
        refinements = [r for r in (refinements or []) if r in REFINEMENTS]
        pq = self.parse(query)
        n = self.f.n
        w = self.cfg["weights"]
        signals: dict[str, np.ndarray] = {}
        weights: dict[str, float] = {}
        notices: list[str] = []

        content_text = self._content_text(pq)
        expanded = content_text + " " + " ".join(DNA_BY_KEY[d].label for d, v in pq.dna.items() if v > 0)
        q_sem = self.f.embedder.transform([expanded])[0]
        signals["semantic"] = (self.f.semantic @ q_sem) * self.text_conf
        weights["semantic"] = w["semantic"]
        q_lex = normalize(self.f.lexical_vectorizer.transform([content_text]))
        if q_lex.nnz:
            signals["lexical"] = np.asarray((self.f.lexical @ q_lex.T).todense()).ravel() * self.text_conf
            weights["lexical"] = w["lexical"]
        if pq.genres or pq.excluded_genres:
            gs = np.zeros(n)
            for i, s in enumerate(self.genre_sets):
                if pq.genres:
                    gs[i] = len(s & set(pq.genres)) / len(pq.genres)
                if s & set(pq.excluded_genres):
                    gs[i] -= 1.0
            signals["genre"] = gs
            weights["genre"] = w["genre"]

        dna_w = dict(pq.dna)
        strength = self.cfg["refinement_strength"]
        for r in refinements:
            for d, v in _REFINE_DNA.get(r, {}).items():
                dna_w[d] = dna_w.get(d, 0) + v * (1 + strength)
        if dna_w:
            vec = np.array([dna_w.get(k2, 0.0) for k2 in DNA_KEYS])
            # trust observed evidence fully, classifier estimates at 60%, missing not at all
            conf = np.choose(self.prov.astype(int), [0.0, 0.6, 1.0])
            signals["dna"] = ((self.dna * conf) @ vec) / np.abs(vec).sum()
            weights["dna"] = w["dna"] * (1.4 if refinements else 1.0)
        if pq.themes and self.themes is not None:
            T = self.themes
            idx = [T.keys.index(k) for k in pq.themes]
            w_vec = np.array([pq.themes[k] for k in pq.themes])
            conf = np.choose(T.provenance[:, idx].astype(int), [0.0, 0.6, 1.0])
            signals["theme"] = (T.scores[:, idx] * conf) @ w_vec / np.abs(w_vec).sum()
            weights["theme"] = 0.5
            if any(p in ("black comedy", "black comedies") for p in pq.theme_phrases):
                notices.append("Read \"black comedy\" as comedies from Black cinema. For dark humour, search "
                               "\"dark comedy\".")
        if pq.references:
            signals["reference"] = self.content.similarity_rows(np.array(pq.references)).mean(axis=0)
            weights["reference"] = w["reference"]
        quality = self.bayes_pct.copy()
        if pq.hidden_gem or "less_mainstream" in refinements:
            quality = self.bayes_pct - (0.45 + 0.5 * strength) * self.pop_pct
        elif pq.mainstream:
            quality = 0.5 * self.bayes_pct + 0.5 * self.pop_pct
        signals["quality"] = quality
        weights["quality"] = w["quality"] * (3.0 if (pq.hidden_gem or "less_mainstream" in refinements) else 1.0)
        if personal is not None and np.any(personal):
            signals["personal"] = personal
            weights["personal"] = w["personal"]
        if "older" in refinements:
            yr = np.nan_to_num(self.years, nan=np.nanmedian(self.years))
            signals["era"] = 1 - (yr - yr.min()) / max(1, yr.max() - yr.min())
            weights["era"] = 0.25 * (1 + strength)
        runtime_known = np.isfinite(self.runtimes)
        if "shorter" in refinements or pq.runtime_max or pq.runtime_min:
            if runtime_known.sum() < 0.2 * n:
                notices.append("Runtime data is not available for most movies in this catalogue, so runtime "
                               "preferences could not be applied.")
            elif "shorter" in refinements:
                rt = np.where(runtime_known, self.runtimes, np.nanmedian(self.runtimes))
                signals["runtime"] = 1 - (rt - rt.min()) / max(1, rt.max() - rt.min())
                weights["runtime"] = 0.25 * (1 + strength)

        # hard filters
        mask = np.ones(n, bool)
        allow_new = self.content_only if not pq.hidden_gem else np.zeros(n, bool)
        mask &= (self.counts >= (1 if pq.hidden_gem else 2)) | allow_new
        if pq.hidden_gem:
            mask &= (self.bayes_pct >= 0.7) & (self.counts >= 50)
        if pq.year_min is not None:
            mask &= np.nan_to_num(self.years, nan=-1) >= pq.year_min
        if pq.year_max is not None:
            mask &= np.nan_to_num(self.years, nan=1e9) <= pq.year_max
        if runtime_known.sum() >= 0.2 * n:
            if pq.runtime_max:
                mask &= ~runtime_known | (self.runtimes <= pq.runtime_max)
            if pq.runtime_min:
                mask &= ~runtime_known | (self.runtimes >= pq.runtime_min)
        if self.themes is not None and any(v > 0 for v in pq.themes.values()):
            # an explicitly requested theme is a requirement, not a preference
            T = self.themes
            want = [T.keys.index(k) for k, v in pq.themes.items() if v > 0]
            has_theme = (T.scores[:, want] >= 0.3).any(axis=1)
            labels = ", ".join(THEME_BY_KEY[T.keys[j]].label for j in want)
            n_ok = int((mask & has_theme).sum())
            if n_ok >= 5:
                mask &= has_theme
                notices.append(f"Showing only films with {labels} evidence from viewer tags or the tag genome "
                               f"({n_ok} match your other filters). Films nobody has tagged can be missing.")
            else:
                notices.append(f"Only {n_ok} films have {labels} evidence and match every other filter, so closely "
                               f"related films are shown too.")
        for r in pq.references:
            mask[r] = False
        if exclude:
            mask[list(exclude)] = False
        if not mask.any():
            notices.append("No movies matched every constraint; showing the closest matches without the era filter.")
            mask = self.counts >= 1

        cand = np.where(mask)[0]
        norm = {}
        for key, s in signals.items():
            v = s[cand].astype(float)
            lo, hi = np.percentile(v, 1), np.max(v)
            norm[key] = np.clip((v - lo) / (hi - lo), 0, 1) if hi - lo > 1e-9 else np.zeros_like(v)
        total = sum(weights.values())
        score = sum(weights[k2] * norm[k2] for k2 in norm) / total
        if pq.themes.get("standup", 0) <= 0:      # specials only rank high when asked for
            su = self.standup[cand]
            score = score * np.where(su == 1.0, 0.4, np.where(su == 0.5, 0.7, 1.0))
        top = np.argsort(-score)[:k]
        results = []
        for pos in top:
            i = int(cand[pos])
            breakdown = {k2: round(float(weights[k2] * norm[k2][pos] / total), 4) for k2 in norm}
            results.append({"index": i, "score": round(float(score[pos]), 4), "breakdown": breakdown,
                            "explanation": self._explain(i, pq, breakdown, refinements)})
        return {"interpretation": self._interpretation(pq, refinements), "notices": notices,
                "weights": {k2: round(v / total, 3) for k2, v in weights.items()}, "results": results,
                "candidates_considered": int(mask.sum())}

    def _content_text(self, pq: ParsedQuery) -> str:
        """The query minus words that are about constraints, not content ("hidden gem", "last decade")."""
        t = pq.text
        for phrase in pq.theme_phrases:               # "black film": the theme signal handles it, not word matching
            t = re.sub(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", " ", t)
        for phrase in _GEM + _MAINSTREAM:
            t = t.replace(phrase, " ")
        t = re.sub(r"\b(last|past) (decade|ten years|\d+ years|few years|five years)\b", " ", t)
        t = re.sub(r"\b((19|20)?\d0s|before \d{4}|after \d{4}|since \d{4}|recent|classic|short|shorter|long)\b",
                   " ", t)
        t = re.sub(r"\b(recommend|give me|find me|i want|something|movies?|films?|from the|old|older)\b", " ", t)
        return re.sub(r"\s+", " ", t).strip() or pq.text

    def _interpretation(self, pq: ParsedQuery, refinements: list[str]) -> dict:
        return {
            "genres": pq.genres, "excluded_genres": pq.excluded_genres,
            "traits": [{"key": k, "label": DNA_BY_KEY[k].label, "direction": "more" if v > 0 else "less"}
                       for k, v in pq.dna.items()],
            "themes": [{"key": k, "label": THEME_BY_KEY[k].label, "direction": "more" if v > 0 else "less"}
                       for k, v in pq.themes.items()],
            "references": pq.reference_phrases,
            "year_min": pq.year_min, "year_max": pq.year_max, "hidden_gem": pq.hidden_gem,
            "runtime_max": pq.runtime_max, "runtime_min": pq.runtime_min,
            "refinements": [REFINEMENTS[r] for r in refinements],
            "unmatched_terms": pq.unmatched_terms,
            "relative_year_basis": self.catalog_year,
        }

    def _explain(self, i: int, pq: ParsedQuery, breakdown: dict, refinements: list[str]) -> list[str]:
        out = []
        if pq.references:
            best = max(pq.references, key=lambda r: self.content.similarity_rows(np.array([r]))[0, i])
            pair = self.content.explain_pair(best, i)
            out.append(f"Similar to {self.titles[best]}: " + ("; ".join(pair["reasons"][:2]) or "overall profile"))
        for key, v in pq.themes.items():
            if v <= 0 or self.themes is None:
                continue
            j = self.themes.keys.index(key)
            if self.themes.scores[i, j] < 0.3:
                continue
            label = THEME_BY_KEY[key].label
            if self.themes.provenance[i, j] == 2:
                tags = self.themes.evidence_tags[i].get(key)
                gtags = (self.themes.model_card.get("themes", {}).get(key, {}) or {}).get("genome_tags") or []
                out.append(f"{label}: viewers tagged it " + ", ".join(f'"{t}"' for t in tags[:2]) if tags
                           else f"{label}: high tag-genome relevance for " + ", ".join(f'"{g}"' for g in gtags[:2])
                           if gtags else f"{label}: tag-genome evidence")
            elif self.themes.provenance[i, j] == 1:
                out.append(f"{label} (estimated: watched by the same audiences as films viewers tagged {label})")
        if pq.genres:
            hit = sorted(self.genre_sets[i] & set(pq.genres))
            if hit:
                out.append("Genre match: " + ", ".join(hit))
        wanted = {k for k, v in pq.dna.items() if v > 0} | {d for r in refinements for d in _REFINE_DNA.get(r, {})}
        shown = 0
        for key in sorted(wanted, key=lambda k: -self.dna[i, DNA_KEYS.index(k)]):
            j = DNA_KEYS.index(key)
            if self.dna[i, j] >= 0.4 and shown < 2:
                shown += 1
                src = {2: "viewer tags", 1: "estimated from similar films", 0: "limited evidence"}[int(self.prov[i, j])]
                out.append(f"Strong on {DNA_BY_KEY[key].label} ({self.dna[i, j]:.0%}, {src})")
        if pq.hidden_gem or "less_mainstream" in refinements:
            out.append(f"Lesser-known: {int(self.counts[i])} ratings, top {max(1, int(np.ceil(100 - self.bayes_pct[i] * 100)))}% "
                       f"by community rating")
        if breakdown.get("semantic", 0) >= 0.08 and len(out) < 3:
            out.append("Its description and tags are semantically close to your request")
        if breakdown.get("lexical", 0) >= 0.06 and len(out) < 3:
            out.append("Shares key words with your request")
        return out[:4] or ["Best overall match across description, tags and genres"]
