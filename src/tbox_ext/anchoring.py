"""Ancorarea: pentru fiecare candidat, care clase din TBox-80 pot fi parintele lui?

B0 (baseline lexical): suprapunere de cuvinte ponderata IDF + bonus "cap de sintagma"
    ("deep reinforcement learning" se termina cu "reinforcement learning" -> parinte probabil).
B1 (baseline neuronal): cei mai apropiati vecini in spatiul embeddings.
B2 (embeddings + LLM) este in rerank.py: LLM-ul alege dintre cei top-k din B1.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .embeddings import cosine_topk


@dataclass
class ClassIndex:
    """Clasele din TBox-80, cu embeddings deja calculate (vectori normalizati L2)."""
    ids: list[str]
    labels: list[str]
    vectors: np.ndarray | None = None
    n_children: list[int] | None = None

    def __post_init__(self):
        if len(self.ids) != len(self.labels):
            raise ValueError("ids si labels trebuie sa aiba aceeasi lungime")
        if self.vectors is not None and self.vectors.shape[0] != len(self.ids):
            raise ValueError("cate un vector pentru fiecare clasa")
        self.pos = {t: i for i, t in enumerate(self.ids)}


# ---------------------------------------------------------------- B0: lexical
class LexicalAnchorer:
    HEAD_BONUS = 2.0

    def __init__(self, classes: ClassIndex):
        self.c = classes
        self.tokens = [lab.lower().split() for lab in classes.labels]
        df: dict[str, int] = defaultdict(int)
        self.inv: dict[str, list[int]] = defaultdict(list)
        for i, toks in enumerate(self.tokens):
            for t in set(toks):
                df[t] += 1
                self.inv[t].append(i)
        n = max(1, len(self.tokens))
        self.idf = {t: math.log((n + 1) / (f + 0.5)) for t, f in df.items()}

    def topk(self, label: str, k: int = 10) -> list[tuple[str, float]]:
        q = label.lower().split()
        qset = set(q)
        scores: dict[int, float] = defaultdict(float)
        for t in qset:
            for i in self.inv.get(t, ()):
                scores[i] += self.idf.get(t, 0.0)
        out = []
        for i, s in scores.items():
            ct = self.tokens[i]
            if ct == q:                       # identic = ar fi duplicat, nu parinte
                continue
            if len(ct) < len(q) and q[-len(ct):] == ct:
                s += self.HEAD_BONUS * len(ct)
            nc = self.c.n_children[i] if self.c.n_children else 0
            out.append((s, len(ct), nc, self.c.ids[i]))
        out.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        return [(cid, round(s, 4)) for s, _, _, cid in out[:k]]


# ---------------------------------------------------------------- B1: embeddings
def embedding_topk(cand_vectors: np.ndarray, classes: ClassIndex, k: int = 10
                   ) -> list[list[tuple[str, float]]]:
    if classes.vectors is None:
        raise ValueError("ClassIndex fara vectori: rulati intai notebook-ul de embeddings")
    idx, sc = cosine_topk(cand_vectors, classes.vectors, k)
    return [[(classes.ids[j], float(round(s, 6))) for j, s in zip(ri, rs)] for ri, rs in zip(idx, sc)]


def exclude(options: list[tuple[str, float]], forbidden: set[str]) -> list[tuple[str, float]]:
    return [(p, s) for p, s in options if p not in forbidden]


def apply_tau(options: list[tuple[str, float]], tau: float | None) -> list[tuple[str, float]]:
    """Functia de ancorare din Cursul 8: alpha_{k,tau}(t) = top_k {(s, sim) : sim >= tau}.
    Daca nu ramane niciun candidat, termenul merge la expert (nu se propune nicio axioma).
    tau depinde de modelul de embeddings: se calibreaza pe date (ex. pe holdout), nu se ghiceste."""
    if tau is None:
        return list(options)
    return [(p, s) for p, s in options if s >= tau]


BELOW_TAU = "below_tau: no candidate above the similarity threshold; send to expert"
