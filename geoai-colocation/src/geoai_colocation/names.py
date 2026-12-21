"""Name similarity between school and nursery names (feature: name_token_similarity)."""
from __future__ import annotations
import re
import unicodedata

try:  # preferred
    from rapidfuzz import fuzz as _fuzz
except ImportError:  # pragma: no cover - fallback keeps the pipeline runnable
    _fuzz = None

STOPWORDS = frozenset("""
government govt gov school schools vidyalaya vidyalay shala pathshala primary prathmik prathamik
secondary madhyamik higher upper middle high senior junior kendra centre center anganwadi aanganwadi
awc nursery pre preschool balwadi zp zpp zilla parishad gps ups mps hs hss the of no number and
english eng marathi urdu hindi semi medium night college jr sr international public academy convent
cbse icse vidya mandir niketan prashala vidyamandir kanya mulanchi mulinchi mula muli boys girls
municipal corporation nagarpalika mahanagarpalika mnp np pvt private aided unaided st
road chauk chowk ward
""".split())

# Spelling variants common in Marathi/Hindi place names → canonical form
_VARIANT_MAP = {}
for _canon, _variants in {
    "gavthan": ("gaothan", "gathon", "goathan", "gavathan"),
    "wasti": ("vasti",),
    "wadi": ("vadi",),
    "nagar": ("ngr",),
    "peth": ("paith", "petha"),
    "tanda": ("tanda",),
}.items():
    _VARIANT_MAP[_canon] = _canon
    for _v in _variants:
        _VARIANT_MAP[_v] = _canon


def normalize(name: str | None, variants: bool = True) -> list[str]:
    """variants=False reproduces the pre-§6.4 behaviour (no spelling-variant folding)."""
    if not name:
        return []
    s = unicodedata.normalize("NFKD", str(name)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    toks = [t for t in s.split() if t not in STOPWORDS and not t.isdigit() and len(t) > 1]
    if variants:
        toks = [_VARIANT_MAP.get(t, t) for t in toks]
    return toks


def _token_set_ratio(a: list[str], b: list[str]) -> float:
    """Minimal re-implementation of rapidfuzz.fuzz.token_set_ratio (0-100)."""
    from difflib import SequenceMatcher
    sa, sb = set(a), set(b)
    inter = " ".join(sorted(sa & sb))
    ta = (inter + " " + " ".join(sorted(sa - sb))).strip()
    tb = (inter + " " + " ".join(sorted(sb - sa))).strip()
    r = lambda x, y: 100.0 * SequenceMatcher(None, x, y).ratio()
    return max(r(inter, ta), r(inter, tb), r(ta, tb)) if inter else r(ta, tb)


def _token_sim(t: str, u: str) -> float:
    if t == u:
        return 1.0
    if _fuzz is not None:
        return _fuzz.ratio(t, u) / 100.0
    from difflib import SequenceMatcher
    return SequenceMatcher(None, t, u).ratio()


def name_token_similarity(school_name: str | None, nursery_name: str | None,
                          idf: dict[str, float] | None = None, variants: bool = True) -> float:
    """0-100. Returns 0 when either name has no informative tokens left.
    When idf is provided, tokens are weighted by their IDF (inverse document frequency)
    to down-weight common tokens shared across many AWCs."""
    a, b = normalize(school_name, variants), normalize(nursery_name, variants)
    if not a or not b:
        return 0.0
    if idf is not None:
        sa = list(dict.fromkeys(a))
        sb = list(dict.fromkeys(b))
        oov = max(idf.values(), default=1.0)
        w = lambda t: idf.get(t, oov)
        candidates = sorted(
            ((_token_sim(t, u), i, j) for i, t in enumerate(sa) for j, u in enumerate(sb)),
            reverse=True,
        )
        used_a, used_b = set(), set()
        num, den = 0.0, 0.0
        for sim, i, j in candidates:
            if sim < 0.85:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i); used_b.add(j)
            wp = 0.5 * (w(sa[i]) + w(sb[j]))
            num += sim * wp
            den += wp
        den += sum(w(sa[i]) for i in range(len(sa)) if i not in used_a)
        den += sum(w(sb[j]) for j in range(len(sb)) if j not in used_b)
        return 100.0 * num / den if den > 0 else 0.0
    if _fuzz is not None:
        return float(_fuzz.token_set_ratio(" ".join(a), " ".join(b)))
    return _token_set_ratio(a, b)


def build_idf(names: list[str], variants: bool = True) -> dict[str, float]:
    """Compute IDF from a list of names (e.g. all AWC names in a dataset).
    Tokens that appear in many names get a low weight."""
    import math as _math
    from collections import Counter
    doc_freq: Counter = Counter()
    n_docs = 0
    for name in names:
        toks = set(normalize(name, variants))
        if toks:
            n_docs += 1
            doc_freq.update(toks)
    if n_docs == 0:
        return {}
    return {t: 1.0 + _math.log((n_docs + 1) / (1 + df)) for t, df in doc_freq.items()}
