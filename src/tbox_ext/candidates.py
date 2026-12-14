"""Extragerea conceptelor candidate din abstracte.

Pasi (in Spark se fac distribuit; aici sunt functiile de pe fiecare partitie / de pe driver):
  1. n-grame normalizate per document -> frecventa pe documente (doc_freq)     [Spark: explode + groupBy]
  2. scor C-value: favorizeaza termenii lungi si penalizeaza n-gramele care apar
     doar ca bucata dintr-un termen mai lung ("reinforcement" din "reinforcement learning")
  3. eliminam ce exista deja in TBox-80 (eticheta sau sinonim)
  4. pastram top N si colectam cateva propozitii-context pentru fiecare
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from typing import Iterable, Mapping

from .text import doc_ngrams, normalize_term


def candidate_id(norm: str) -> str:
    """ID stabil si reproductibil (SHA-256, nu MD5)."""
    return "cand_" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def count_doc_freq(docs: Iterable[str], n_min: int = 1, n_max: int = 4) -> Counter:
    """Varianta locala a pasului 1 (pentru teste). In Databricks se face cu Spark."""
    c: Counter = Counter()
    for d in docs:
        c.update(doc_ngrams(d, n_min, n_max))
    return c


def c_value(doc_freq: Mapping[str, int]) -> dict[str, float]:
    """C-value (Frantzi et al., 2000), adaptat: log2(|a|+1) ca sa nu anuleze unigramele.

    C(a) = log2(|a|+1) * f(a)                                  daca a nu e inclus in alt termen
    C(a) = log2(|a|+1) * (f(a) - media f(b) pentru b care il contin)   altfel
    """
    containers: dict[str, list[int]] = defaultdict(list)
    for term, f in doc_freq.items():
        toks = term.split()
        n = len(toks)
        if n < 2:
            continue
        seen = set()
        for i in range(n):
            for j in range(i + 1, n + 1):
                if j - i == n:
                    continue
                sub = " ".join(toks[i:j])
                if sub in doc_freq and sub not in seen:
                    seen.add(sub)
                    containers[sub].append(f)
    out: dict[str, float] = {}
    for term, f in doc_freq.items():
        w = math.log2(len(term.split()) + 1)
        nested = containers.get(term)
        out[term] = w * (f - (sum(nested) / len(nested) if nested else 0.0))
    return out


def select_candidates(doc_freq: Mapping[str, int], existing_index: Mapping[str, str],
                      min_doc_freq: int = 15, max_candidates: int = 20000) -> list[dict]:
    """Pasii 2-4 (fara contexte). Intoarce lista de dict-uri sortata dupa scor."""
    df = {t: f for t, f in doc_freq.items() if f >= min_doc_freq}
    cv = c_value(df)
    rows = []
    for term, f in df.items():
        if term in existing_index:          # exista deja in TBox-80
            continue
        if cv[term] <= 0:                   # apare doar in interiorul unui termen mai lung
            continue
        rows.append({"candidate_id": candidate_id(term), "label": term, "doc_freq": int(f),
                     "c_value": round(cv[term], 4), "n_tokens": len(term.split())})
    rows.sort(key=lambda r: (-r["c_value"], r["label"]))
    return rows[:max_candidates]


def pick_contexts(pairs: Iterable[tuple[str, str]], k: int = 5, max_chars: int = 400) -> dict[str, list[str]]:
    """Din perechi (termen, propozitie) pastreaza k propozitii distincte per termen.

    Ordinea e determinista (dupa hash-ul propozitiei), ca rularile sa fie reproductibile.
    """
    bucket: dict[str, dict[str, str]] = defaultdict(dict)
    for term, sent in pairs:
        s = sent.strip()[:max_chars]
        h = hashlib.sha256(s.encode("utf-8")).hexdigest()
        bucket[term][h] = s
    return {t: [d[h] for h in sorted(d)[:k]] for t, d in bucket.items()}


def candidate_text(label: str, contexts: list[str], max_contexts: int = 3, max_chars: int = 1200) -> str:
    """Textul din care se calculeaza embedding-ul unui candidat."""
    body = " ".join(contexts[:max_contexts])
    return (label + ": " + body)[:max_chars]


def discovery_coverage(candidate_labels: Iterable[str], holdout_labels: Mapping[str, str]) -> dict:
    """Cate concepte ascunse (holdout) au fost redescoperite ca termeni candidati.

    holdout_labels: {topic_id: eticheta}. Util pentru depanare; metrica oficiala o calculeaza B.
    """
    cands = {normalize_term(x) for x in candidate_labels}
    hits = {t for t, lab in holdout_labels.items() if normalize_term(lab) in cands}
    n = len(holdout_labels)
    return {"n_holdout": n, "n_found": len(hits), "coverage": (len(hits) / n) if n else 0.0,
            "found_ids": sorted(hits)}
