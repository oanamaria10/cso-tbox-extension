"""Citirea Computer Science Ontology (CSO) din dump-ul CSV de triple si operatii pe ierarhie.

Formatul asteptat (verificati la descarcare, pe cso.kmi.open.ac.uk/downloads):
    "<https://cso.kmi.open.ac.uk/topics/machine_learning>","<http://cso.kmi.open.ac.uk/schema/cso#superTopicOf>","<https://cso.kmi.open.ac.uk/topics/deep_learning>"
Parserul accepta URI-uri cu sau fara <>, http sau https.

Semantica relatiilor folosite:
    A superTopicOf B          -> A este parinte al lui B (in OWL: B subClassOf A)
    A relatedEquivalent B     -> sinonime
    A preferentialEquivalent B-> B este forma preferata a lui A
    A contributesTo B         -> legatura slaba, NU e ierarhie (nu o folosim ca parinte)
"""
from __future__ import annotations

import re

import csv
import io
import random
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import unquote

from .text import normalize_term

TOPIC_MARK = "/topics/"
HIER = "superTopicOf"
EQUIV = ("relatedEquivalent", "preferentialEquivalent")


def _strip(uri: str) -> str:
    u = uri.strip()
    if u.startswith("<") and u.endswith(">"):
        u = u[1:-1]
    return u


_LITERAL = re.compile(r'^"?(.*?)"?(@[A-Za-z][A-Za-z\-]*)?(\^\^\S+)?\s*\.?\s*$', re.S)


def clean_literal(o: str) -> str:
    """'"3d video"@en .' -> '3d video'. Dump-ul CSV CSO are eticheta cu tag de limba si ' .' la final."""
    m = _LITERAL.match(o.strip())
    return (m.group(1) if m else o).strip().strip('"').strip()


def local_name(uri: str) -> str:
    u = _strip(uri)
    if "#" in u:
        return u.rsplit("#", 1)[1]
    return u.rstrip("/").rsplit("/", 1)[-1]


def is_topic(uri: str) -> bool:
    return TOPIC_MARK in _strip(uri)


def topic_id(uri: str) -> str:
    return unquote(local_name(uri))


def parse_triples_csv(text_or_lines: str | Iterable[str]) -> Iterable[tuple[str, str, str]]:
    """Intoarce (subiect, predicat_local, obiect) din CSV-ul de triple CSO."""
    if isinstance(text_or_lines, str):
        text_or_lines = io.StringIO(text_or_lines)
    for row in csv.reader(text_or_lines):
        if len(row) < 3:
            continue
        s, p, o = row[0], row[1], row[2]
        yield _strip(s), local_name(p), _strip(o)


@dataclass
class Taxonomy:
    """Ierarhia CSO in memorie. ~15k noduri incap usor pe driver-ul Databricks."""

    labels: dict[str, str] = field(default_factory=dict)          # topic_id -> eticheta
    parents: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    children: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    equivalents: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    preferred: dict[str, str] = field(default_factory=dict)       # topic_id -> forma preferata

    # ---------- construire ----------
    @classmethod
    def from_triples(cls, triples: Iterable[tuple[str, str, str]],
                     relations_used: Iterable[str] = (HIER, *EQUIV)) -> "Taxonomy":
        rel_ok = set(relations_used)
        tx = cls()
        for s, p, o in triples:
            if p == "label" and is_topic(s):
                tx.labels[topic_id(s)] = clean_literal(o)
                continue
            if p not in rel_ok or not (is_topic(s) and is_topic(o)):
                continue
            a, b = topic_id(s), topic_id(o)
            if a == b:
                continue
            tx._ensure(a), tx._ensure(b)
            if p == HIER:
                tx.children[a].add(b)
                tx.parents[b].add(a)
            elif p in EQUIV:
                tx.equivalents[a].add(b)
                tx.equivalents[b].add(a)
                if p == "preferentialEquivalent":
                    tx.preferred[a] = b
        return tx

    @classmethod
    def from_edges(cls, topics: Iterable[tuple[str, str]], edges: Iterable[tuple[str, str, str]]) -> "Taxonomy":
        """Din tabelele silver: topics=(topic_id, label), edges=(src, rel, dst)."""
        tx = cls()
        for tid, lab in topics:
            tx.labels[tid] = lab
        for a, rel, b in edges:
            tx._ensure(a), tx._ensure(b)
            if rel == HIER:
                tx.children[a].add(b)
                tx.parents[b].add(a)
            elif rel in EQUIV:
                tx.equivalents[a].add(b)
                tx.equivalents[b].add(a)
                if rel == "preferentialEquivalent":
                    tx.preferred[a] = b
        return tx

    def _ensure(self, t: str) -> None:
        if t not in self.labels:
            self.labels[t] = unquote(t).replace("_", " ")

    # ---------- interogari ----------
    @property
    def topics(self) -> list[str]:
        return sorted(self.labels)

    def roots(self) -> list[str]:
        """Noduri fara parinte care au copii (sinonimele izolate nu sunt radacini)."""
        return sorted(t for t in self.labels if not self.parents.get(t) and self.children.get(t))

    def depths(self) -> dict[str, int]:
        """Adancimea minima de la o radacina (BFS). Nodurile neconectate primesc -1."""
        d: dict[str, int] = {}
        q = deque()
        for r in self.roots():
            d[r] = 0
            q.append(r)
        while q:
            u = q.popleft()
            for c in self.children.get(u, ()):
                if c not in d:
                    d[c] = d[u] + 1
                    q.append(c)
        for t in self.labels:
            d.setdefault(t, -1)
        return d

    def ancestors(self, t: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.parents.get(t, ()))
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(self.parents.get(u, ()))
        return seen

    def path_to_root(self, t: str, max_len: int = 8) -> list[str]:
        """Un drum (cel mai scurt) de la radacina la t, ca etichete. Folosit in prompt-ul LLM."""
        depth = self.depths_cache()
        path = [t]
        cur = t
        while self.parents.get(cur) and len(path) < max_len:
            cur = min(self.parents[cur], key=lambda p: (depth.get(p, 99), p))
            path.append(cur)
        return [self.labels[x] for x in reversed(path)]

    def depths_cache(self) -> dict[str, int]:
        if not hasattr(self, "_depths"):
            self._depths = self.depths()  # type: ignore[attr-defined]
        return self._depths  # type: ignore[attr-defined]

    def equivalence_class(self, t: str) -> set[str]:
        seen = {t}
        stack = [t]
        while stack:
            u = stack.pop()
            for v in self.equivalents.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen

    def normalized_label_index(self) -> dict[str, str]:
        """eticheta_normalizata -> topic_id (inclusiv sinonimele). Folosit ca sa excludem
        din candidati ce exista deja in TBox."""
        idx: dict[str, str] = {}
        for t, lab in self.labels.items():
            for form in (lab, t):
                n = normalize_term(form)
                if n:
                    idx.setdefault(n, t)
        return idx

    def class_text(self, t: str, max_children: int = 8) -> str:
        """Textul din care se calculeaza embedding-ul unei clase:
        eticheta + parinti + cativa copii. Se calculeaza DOAR pe TBox-80 (fara scurgeri din holdout)."""
        lab = self.labels[t]
        ps = sorted(self.labels[p] for p in self.parents.get(t, ()))[:3]
        cs = sorted(self.labels[c] for c in self.children.get(t, ()))[:max_children]
        syn = sorted(self.labels[e] for e in self.equivalents.get(t, ()))[:3]
        parts = [lab]
        if ps:
            parts.append("subfield of " + ", ".join(ps))
        if cs:
            parts.append("includes " + ", ".join(cs))
        if syn:
            parts.append("also called " + ", ".join(syn))
        return "; ".join(parts)

    # ---------- restrictie (TBox-80) ----------
    def without(self, removed: set[str]) -> "Taxonomy":
        """Copie a taxonomiei fara nodurile din `removed` (si fara muchiile lor)."""
        tx = Taxonomy()
        for t, lab in self.labels.items():
            if t not in removed:
                tx.labels[t] = lab
        for a, cs in self.children.items():
            if a in removed:
                continue
            for b in cs:
                if b not in removed:
                    tx.children[a].add(b)
                    tx.parents[b].add(a)
        for a, es in self.equivalents.items():
            if a in removed:
                continue
            for b in es:
                if b not in removed:
                    tx.equivalents[a].add(b)
        tx.preferred = {a: b for a, b in self.preferred.items() if a not in removed and b not in removed}
        return tx


def holdout_stub(tx: Taxonomy, fraction: float = 0.2, seed: int = 42, min_depth: int = 2
                 ) -> tuple[set[str], dict[str, list[str]]]:
    """STUB pentru Membrul A, pana cand Membrul B livreaza holdout-ul oficial (gold.holdout).

    Alege aleator `fraction` din frunzele (fara copii) de adancime >= min_depth, stratificat pe adancime.
    Odata cu un nod scoate si sinonimele lui (altfel conceptul ar ramane vizibil sub alt nume).
    Intoarce (noduri_scoase, {nod_scos: [parintii_adevarati_ramasi_in_TBox80]}).
    """
    rng = random.Random(seed)
    depth = tx.depths()
    by_depth: dict[int, list[str]] = defaultdict(list)
    for t in tx.topics:
        if depth[t] >= min_depth and not tx.children.get(t) and t not in tx.preferred:
            by_depth[depth[t]].append(t)
    chosen: set[str] = set()
    for d in sorted(by_depth):
        pool = sorted(by_depth[d])
        k = round(len(pool) * fraction)
        chosen.update(rng.sample(pool, k) if k else [])
    removed: set[str] = set()
    for t in chosen:
        removed |= tx.equivalence_class(t)
    gold = {t: sorted(p for p in tx.parents.get(t, ()) if p not in removed) for t in sorted(chosen)}
    gold = {t: ps for t, ps in gold.items() if ps}
    return removed, gold
