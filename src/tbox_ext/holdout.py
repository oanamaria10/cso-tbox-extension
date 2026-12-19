"""Holdout-ul OFICIAL (Membrul B): 20% din noțiunile CSO ascunse, ca sa putem masura ancorarea.

Inlocuieste `cso.holdout_stub` (provizoriu, scris de Membrul A). Iesirea are exact schema
`gold.holdout`: topic_id, label, depth, gold_parents, holdout_version.

Reguli (toate verificate in `verify_holdout`):
  * se aleg doar FRUNZE (fara copii) cu adancime >= min_depth: scoaterea unei frunze nu rupe arborele;
  * alegerea e reproductibila (seed) si stratificata pe adancime (metoda celui mai mare rest, deci
    numarul total este exact round(fraction * |candidati|), nu "aproximativ");
  * o noțiune se scoate IMPREUNA cu sinonimele ei (relatedEquivalent / preferentialEquivalent),
    altfel sistemul ar "vedea" conceptul sub alt nume (scurgere de informatie, D6);
  * fiecare noțiune ascunsa pastreaza cel putin un parinte in TBox-80, altfel nu se poate evalua.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .cso import Taxonomy

HOLDOUT_COLUMNS = ("topic_id", "label", "depth", "gold_parents", "holdout_version")


def _class_representative(tx: Taxonomy, t: str) -> str:
    """Un singur reprezentant per clasa de sinonime (forma preferata, altfel id-ul minim)."""
    cls = tx.equivalence_class(t)
    pref = [x for x in cls if x not in tx.preferred]       # `preferred[a]=b`: a e varianta, b e forma preferata
    return min(pref or cls)


def eligible_representatives(tx: Taxonomy, min_depth: int) -> dict[str, int]:
    """reprezentant -> adancime, pentru clasele de sinonime eligibile pentru holdout."""
    depth = tx.depths()
    seen: set[str] = set()
    out: dict[str, int] = {}
    for t in tx.topics:
        if t in seen:
            continue
        cls = tx.equivalence_class(t)
        seen |= cls
        if any(tx.children.get(x) for x in cls):           # un membru cu copii: nu e frunza
            continue
        rep = _class_representative(tx, t)
        d = min(depth[x] for x in cls)
        if d >= min_depth and tx.parents.get(rep):
            out[rep] = d
    return out


def _allocate(sizes: dict[int, int], fraction: float) -> dict[int, int]:
    """Numarul de alese per strat: metoda celui mai mare rest, suma = round(fraction * total)."""
    total = sum(sizes.values())
    target = round(total * fraction)
    quota = {d: n * fraction for d, n in sizes.items()}
    take = {d: int(q) for d, q in quota.items()}
    missing = target - sum(take.values())
    by_rest = sorted(quota, key=lambda d: (-(quota[d] - take[d]), d))
    for d in by_rest[:max(missing, 0)]:
        if take[d] < sizes[d]:
            take[d] += 1
    return take


def make_holdout(tx: Taxonomy, fraction: float = 0.2, seed: int = 42, min_depth: int = 2,
                 version: str | None = None) -> tuple[set[str], list[dict]]:
    """Intoarce (noduri_scoase, randuri gold.holdout). `noduri_scoase` include sinonimele."""
    if not 0 < fraction < 1:
        raise ValueError("fraction trebuie sa fie in (0, 1)")
    version = version or f"v1-seed{seed}-f{fraction:g}-d{min_depth}"
    reps = eligible_representatives(tx, min_depth)
    by_depth: dict[int, list[str]] = defaultdict(list)
    for r, d in reps.items():
        by_depth[d].append(r)
    take = _allocate({d: len(v) for d, v in by_depth.items()}, fraction)
    rng = random.Random(seed)
    chosen: list[str] = []
    for d in sorted(by_depth):
        chosen += rng.sample(sorted(by_depth[d]), take[d])

    removed: set[str] = set()
    for r in chosen:
        removed |= tx.equivalence_class(r)

    depth = tx.depths()
    rows: list[dict] = []
    for r in sorted(chosen):
        cls = tx.equivalence_class(r)
        gp = sorted({p for x in cls for p in tx.parents.get(x, ())} - removed)
        if not gp:                                            # nu ar trebui sa se intample (verificat in verify_holdout)
            removed -= cls
            continue
        rows.append({"topic_id": r, "label": tx.labels[r], "depth": int(depth[r]),
                     "gold_parents": gp, "holdout_version": version})
    return removed, rows


def verify_holdout(tx: Taxonomy, removed: set[str], rows: list[dict], fraction: float, min_depth: int) -> list[str]:
    """Lista de probleme (goala = ok). Rulata inainte de a scrie gold.holdout."""
    problems: list[str] = []
    tb80 = tx.without(removed)
    for r in rows:
        t = r["topic_id"]
        if tx.children.get(t):
            problems.append(f"{t}: nu e frunza")
        if r["depth"] < min_depth:
            problems.append(f"{t}: adancime {r['depth']} < {min_depth}")
        if not r["gold_parents"]:
            problems.append(f"{t}: niciun parinte ramas")
        for p in r["gold_parents"]:
            if p not in tb80.labels:
                problems.append(f"{t}: parintele {p} nu e in TBox-80")
        for s in tx.equivalence_class(t):
            if s not in removed:
                problems.append(f"{t}: sinonimul {s} a ramas in TBox-80 (scurgere)")
    pool = len(eligible_representatives(tx, min_depth))
    expected = round(pool * fraction)
    if abs(len(rows) - expected) > max(1, int(0.02 * expected)):
        problems.append(f"{len(rows)} noțiuni ascunse, asteptat ~{expected}")
    return problems
