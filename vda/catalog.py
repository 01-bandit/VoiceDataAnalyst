"""The catalog holds every connected source and picks the schema parts a question needs.

A large schema does not fit in a prompt, so for each question we score every table by
 - embedding similarity between the question and the table description (Gemini embeddings; skipped with Claude, which has no embeddings API),
 - weighted word overlap (works offline, and catches exact column names),
 - a bonus when a corrected domain value lives in that table,
then keep the top tables and add the tables they join to (one hop).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .correction import COMMON, DomainCorrector, Match, normalize
from .profiler import SourceProfile, TableProfile, profile_source
from .sources import DataSource

SYNONYMS = {
    "revenue": "price payment value amount sales total",
    "sales": "price payment order amount quantity",
    "money": "price payment value amount",
    "customers": "customer client buyer",
    "clients": "customer client",
    "products": "product item",
    "sellers": "seller vendor merchant",
    "reviews": "review score rating comment",
    "delivery": "delivered delivery shipping carrier estimated",
    "late": "delivered estimated delivery date",
    "city": "city town place location",
    "state": "state region",
    "employees": "employee staff worker",
    "rating": "review score rating",
}


def _words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+", normalize(text)):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _cos(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)) or 1.0
    db = math.sqrt(sum(y * y for y in b)) or 1.0
    return num / (da * db)


@dataclass
class Selection:
    source: str
    tables: list[TableProfile]
    score: float


class Catalog:
    def __init__(self, llm=None):
        self.llm = llm
        self.profiles: dict[str, SourceProfile] = {}
        self.corrector = DomainCorrector()
        self._docs: dict[str, str] = {}            # "source.table" -> doc
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._emb: dict[str, list[float]] = {}

    # ---------- connecting ----------
    def add_source(self, src: DataSource) -> SourceProfile:
        if src.name in self.profiles:
            raise ValueError(f"A source named '{src.name}' is already connected.")
        prof = profile_source(src)
        self.profiles[src.name] = prof
        self.corrector.add_values(src.name, prof.values)
        new_keys = []
        for t in prof.tables.values():
            doc = t.doc()
            self._docs[t.key] = doc
            tf = Counter(_words(doc))
            self._tf[t.key] = tf
            self._df.update(set(tf))
            new_keys.append(t.key)
        if self.llm is not None:
            vecs = self.llm.embed([self._docs[k][:2000] for k in new_keys])
            if vecs:
                self._emb.update(dict(zip(new_keys, vecs)))
        return prof

    def remove_source(self, name: str) -> None:
        self.profiles.pop(name, None)
        # Rebuild the indexes from what is left.
        remaining = list(self.profiles.values())
        self.profiles, self.corrector = {}, DomainCorrector()
        self._docs, self._tf, self._df, self._emb = {}, {}, Counter(), {}
        llm, self.llm = self.llm, None
        for p in remaining:
            self.profiles[p.source.name] = p
            self.corrector.add_values(p.source.name, p.values)
            for t in p.tables.values():
                self._docs[t.key] = t.doc()
                self._tf[t.key] = Counter(_words(self._docs[t.key]))
                self._df.update(set(self._tf[t.key]))
        self.llm = llm

    def source(self, name: str) -> DataSource:
        return self.profiles[name].source

    def table(self, key: str) -> TableProfile:
        s, t = key.split(".", 1)
        return self.profiles[s].tables[t]

    # ---------- retrieval ----------
    def _lexical(self, question: str) -> dict[str, float]:
        q = _words(question)
        q += [w for word in list(q) for w in _words(SYNONYMS.get(word + "s", SYNONYMS.get(word, "")))]
        q = [w for w in q if w not in COMMON or w in ("customer", "product", "seller", "order", "review",
                                                      "payment", "price", "city", "state", "category")]
        n = max(len(self._tf), 1)
        scores = {}
        for key, tf in self._tf.items():
            s = 0.0
            for w in set(q):
                if w in tf:
                    s += (1 + math.log(tf[w])) * math.log(1 + n / (1 + self._df[w]))
            if w_in_name := sum(1 for w in set(q) if w in _words(key.split(".", 1)[1])):
                s += 2.0 * w_in_name
            scores[key] = s
        top = max(scores.values(), default=0) or 1.0
        return {k: v / top for k, v in scores.items()}

    def select(self, question: str, matches: list[Match] | None = None, k: int = 5,
               max_tables: int = 9) -> list[Selection]:
        if not self._docs:
            return []
        scores = self._lexical(question)
        if self._emb and self.llm is not None:
            qv = self.llm.embed([question])
            if qv:
                sims = {key: _cos(qv[0], v) for key, v in self._emb.items()}
                lo, hi = min(sims.values()), max(sims.values())
                for key, s in sims.items():
                    scores[key] = scores.get(key, 0) * 0.4 + ((s - lo) / ((hi - lo) or 1)) * 0.6
        for m in matches or []:
            for loc in m.locations:
                key = f"{loc.source}.{loc.table}"
                if key in scores:
                    scores[key] += 0.5
        ranked = sorted(scores, key=scores.get, reverse=True)[:k]
        # Group by source, then add one-hop join neighbours inside each source.
        by_src: dict[str, list[str]] = {}
        for key in ranked:
            by_src.setdefault(key.split(".", 1)[0], []).append(key)
        out = []
        for src, keys in by_src.items():
            chosen = list(keys)
            prof = self.profiles[src]
            for key in keys:
                t = self.table(key)
                neighbours = {fk.ref_table for fk in t.fks}
                neighbours |= {o.table for o in prof.tables.values() if any(fk.ref_table == t.table for fk in o.fks)}
                for nb in sorted(neighbours, key=lambda x: -scores.get(f"{src}.{x}", 0)):
                    nk = f"{src}.{nb}"
                    if nk not in chosen and len(chosen) < max_tables:
                        chosen.append(nk)
            out.append(Selection(src, [self.table(c) for c in chosen], sum(scores[c] for c in keys)))
        out.sort(key=lambda s: -s.score)
        return out

    def summary(self) -> str:
        lines = []
        for name, p in self.profiles.items():
            lines.append(f"{name} [{p.source.kind}]: " + ", ".join(sorted(p.tables)))
        return "\n".join(lines)

    @classmethod
    def from_targets(cls, targets: dict[str, str], llm=None) -> "Catalog":
        from .sources import open_source

        cat = cls(llm)
        for name, target in targets.items():
            cat.add_source(open_source(name, target))
        return cat
