"""Domain word correction: fix misheard names before any SQL is written.

The transcript is compared with the real values stored in the connected
databases (cities, categories, people, products). Each phrase of 1 to 4 words
is matched by spelling (rapidfuzz) and by sound (metaphone), so "sow paolo"
becomes the stored value "sao paulo".
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import jellyfish
from rapidfuzz import fuzz, process

COMMON = set("""
a an the of in on at to for by with from and or not no is are was were be been it its this that these those
what which who whom whose when where why how much many show me give list tell find get see compare versus vs
top bottom best worst most least highest lowest more less than per each every all any some total sum average
mean median count number amount revenue sales sale sold order orders customer customers product products seller
sellers category categories city cities state states country region price prices payment payments review reviews
score rating year years month months week weeks day days quarter last first next previous same now break down
over time trend by between during since until before after only also again please could would can do does did
value values item items rate growth share percent percentage date dates name names type types status delivered
cost costs profit money brought most popular big biggest small smallest new old high low long short
""".split())


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[_\-/]+", " ", s.lower())
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def phonetic(s: str) -> str:
    return " ".join(jellyfish.metaphone(w) for w in s.split() if w)


@dataclass
class Location:
    source: str
    table: str
    column: str


@dataclass
class Match:
    heard: str
    value: str          # exact value as stored in the database
    score: float
    method: str         # exact | fuzzy | phonetic
    locations: list[Location]

    def hint(self) -> str:
        where = ", ".join(f"{l.source}:{l.table}.{l.column}" for l in self.locations[:3])
        return f"'{self.value}' is a stored value in {where}"


@dataclass
class Correction:
    original: str
    corrected: str
    matches: list[Match] = field(default_factory=list)

    @property
    def changed(self) -> list[Match]:
        return [m for m in self.matches if m.method != "exact"]


class DomainCorrector:
    def __init__(self, fuzzy_cutoff: float = 88, phonetic_cutoff: float = 70):
        self.fuzzy_cutoff = fuzzy_cutoff
        self.phonetic_cutoff = phonetic_cutoff
        self.by_norm: dict[str, list[tuple[str, Location]]] = {}
        self.by_sound: dict[str, list[str]] = {}
        self.keys: list[str] = []
        self.small_vocab: list[str] = []   # values from low-cardinality columns, for the ASR hint

    def add_values(self, source: str, values: list[tuple[str, str, str]]) -> None:
        per_col: dict[tuple[str, str], int] = {}
        for _, t, c in values:
            per_col[(t, c)] = per_col.get((t, c), 0) + 1
        for value, table, column in values:
            n = normalize(value)
            if len(n) < 3 or n.isdigit():
                continue
            self.by_norm.setdefault(n, []).append((value, Location(source, table, column)))
            self.by_sound.setdefault(phonetic(n), []).append(n)
            if per_col[(table, column)] <= 100 and n not in self.small_vocab:
                self.small_vocab.append(n)
        self.keys = list(self.by_norm)

    def asr_hint(self, max_chars: int = 600) -> str:
        """Short list of domain words to bias Whisper (passed as initial_prompt)."""
        out, size = [], 0
        for v in self.small_vocab:
            if size + len(v) + 2 > max_chars:
                break
            out.append(v)
            size += len(v) + 2
        return ", ".join(out)

    def _best(self, phrase: str) -> tuple[str, float, str] | None:
        if phrase in self.by_norm:
            return phrase, 100.0, "exact"
        words = phrase.split()
        if len(words) == 1 and (phrase in COMMON or len(phrase) < 4):
            return None
        if all(w in COMMON for w in words) or words[0] in COMMON or words[-1] in COMMON:
            return None  # "in rio de janeiro" should match as "rio de janeiro", not swallow "in"
        best = None
        hit = process.extractOne(phrase, self.keys, scorer=fuzz.ratio, score_cutoff=self.fuzzy_cutoff)
        if hit:
            best = (hit[0], float(hit[1]), "fuzzy")
        for cand in self.by_sound.get(phonetic(phrase), []):
            s = fuzz.ratio(phrase, cand)
            if s >= self.phonetic_cutoff and (best is None or s > best[1]):
                best = (cand, float(s), "phonetic")
        return best

    def correct(self, text: str) -> Correction:
        if not self.keys:
            return Correction(text, text)
        tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[\w']+", text)]
        norm_tokens = [normalize(t[0]) for t in tokens]
        covered = [False] * len(tokens)
        found: list[tuple[int, int, Match]] = []
        for n in (4, 3, 2, 1):
            for i in range(0, len(tokens) - n + 1):
                if any(covered[i:i + n]):
                    continue
                phrase = " ".join(norm_tokens[i:i + n])
                if not phrase or phrase.replace(" ", "").isdigit():
                    continue
                best = self._best(phrase)
                if not best:
                    continue
                key, score, method = best
                entries = self.by_norm[key]
                m = Match(text[tokens[i][1]:tokens[i + n - 1][2]], entries[0][0], score, method,
                          [loc for _, loc in entries])
                found.append((tokens[i][1], tokens[i + n - 1][2], m))
                for j in range(i, i + n):
                    covered[j] = True
        found.sort(key=lambda x: x[0])
        out, last = [], 0
        for start, end, m in found:
            out.append(text[last:start])
            out.append(m.value if m.method != "exact" else text[start:end])
            last = end
        out.append(text[last:])
        return Correction(text, "".join(out), [m for _, _, m in found])
