"""Evaluarea (Membrul B): Hits@k, MRR, Wu-Palmer, acoperire/precizie, consistenta, duplicate, cost uman,
McNemar, kappa, analiza erorilor. Functii pure peste liste de dict-uri (aceleasi coloane ca tabelele),
deci rulabile identic local si in Databricks.

Definitii (toate pe un SET de candidati cu parinti gold cunoscuti = `holdout_oracle`):
  B0, B1 : lista ordonata din `rank`; refuz doar daca scorul B1 rank-1 < tau (cand tau e dat).
  B2     : lista ordonata de LLM (alegerea pe locul 1); parent None = "la expert".
  B3     : B2 + validator: propunerea ramane DOAR daca verdictul (iteratia 0) e `accepted`.
  B4     : propunerea FINALA a buclei (ultima iteratie); ramane doar daca ultimul verdict e `accepted`.
  Corect = parintele propus e UNUL dintre parintii gold. Un refuz NU e corect (Hits@1 il numara ca ratare);
  de aceea B3/B4 raporteaza si acoperirea si precizia.
  Wu-Palmer = 2*d(lca) / (d(a)+d(b)), cu d = adancime+1 (radacina=1), maxim peste parintii gold.
Toate metricile se calculeaza pe INTERSECTIA candidatilor care au randuri pentru toate metodele
(LLM-ul poate rula doar pe un esantion), ca comparatiile sa fie corecte.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Callable, Iterable

from .cso import Taxonomy

METHOD_ORDER = ("B0", "B1", "B2", "B3", "B4")


# ------------------------------------------------------------------ Wu-Palmer
def wu_palmer(tx: Taxonomy, a: str, b: str) -> float:
    depth = tx.depths_cache()
    if a not in tx.labels or b not in tx.labels:
        return 0.0
    anc_a, anc_b = tx.ancestors(a) | {a}, tx.ancestors(b) | {b}
    common = anc_a & anc_b
    if not common:
        return 0.0
    d = lambda t: max(depth.get(t, 0), 0) + 1          # noqa: E731  (radacina = 1)
    return 2 * max(d(c) for c in common) / (d(a) + d(b))


# ------------------------------------------------------------------ rezultate per candidat
def _ranked(rows: list[dict]) -> list[str]:
    return [r["parent_id"] for r in sorted(rows, key=lambda r: r["rank"]) if r["parent_id"] is not None]


def build_outcomes(anchoring: list[dict], validation: list[dict], eval_set: str = "holdout_oracle",
                   tau: float | None = None) -> dict[str, dict[str, dict]]:
    """outcomes[metoda][candidate_id] = {'ranked': [...], 'top1': parent|None, 'anchored': bool,
    'verdict': ..., 'explanation': ..., 'sources': [...]}"""
    rows = [r for r in anchoring if r["eval_set"] == eval_set]
    verd: dict[tuple, dict] = {}
    for v in validation:
        verd[(v["candidate_id"], v["method"], v["iteration"], v["parent_id"])] = v

    by = defaultdict(lambda: defaultdict(list))                     # (metoda, it) -> cand -> randuri
    for r in rows:
        by[(r["method"], r["iteration"])][r["candidate_id"]].append(r)

    out: dict[str, dict[str, dict]] = {m: {} for m in METHOD_ORDER}
    meta = {r["candidate_id"]: r for r in rows}

    def entry(cid, ranked, top1, anchored, verdict=None, expl=None, iteration=0):
        return {"ranked": ranked, "top1": top1, "anchored": anchored, "verdict": verdict, "explanation": expl,
                "iteration": iteration, "label": meta[cid]["label"], "sources": meta[cid].get("context_sources") or []}

    for m in ("B0", "B1"):
        for cid, rs in by[(m, 0)].items():
            ranked = _ranked(rs)
            top = sorted(rs, key=lambda r: r["rank"])[0]
            below = tau is not None and (top["score"] is None or top["score"] < tau)
            out[m][cid] = entry(cid, ranked, None if below or not ranked else ranked[0], not below and bool(ranked))
    for cid, rs in by[("B2", 0)].items():
        ranked = _ranked(rs)
        top1 = ranked[0] if ranked and sorted(rs, key=lambda r: r["rank"])[0]["parent_id"] is not None else None
        out["B2"][cid] = entry(cid, ranked, top1, top1 is not None)
        v = verd.get((cid, "B2", 0, top1)) if top1 else None
        ok = bool(v and v["verdict"] == "accepted")
        out["B3"][cid] = entry(cid, ranked if ok else [], top1 if ok else None, ok,
                               v["verdict"] if v else None, v["explanation"] if v else None)
    last_it: dict[str, int] = {}
    for (m, it), cands in by.items():
        if m == "B4":
            for cid in cands:
                last_it[cid] = max(last_it.get(cid, -1), it)
    for cid, it in last_it.items():
        rs = by[("B4", it)][cid]
        ranked = _ranked(rs)
        first = sorted(rs, key=lambda r: r["rank"])[0]["parent_id"]
        v = verd.get((cid, "B4", it, first)) if first else None
        ok = bool(v and v["verdict"] == "accepted")
        out["B4"][cid] = entry(cid, ranked if ok else [], first if ok else None, ok,
                               v["verdict"] if v else None, v["explanation"] if v else None, it)
    return out


def _correct(top1: str | None, gold: list[str]) -> bool:
    return top1 is not None and top1 in set(gold)


def evaluate_methods(outcomes: dict, gold: dict[str, list[str]], full: Taxonomy,
                     consistent_fn: Callable[[str | None, list[str] | None], bool] | None = None,
                     validation: Iterable[dict] = (), common_only: bool = True) -> dict[str, dict]:
    """Metricile pe metoda. `consistent_fn(parent, sources)` vine din SymbolicValidator.consistent."""
    methods = [m for m in METHOD_ORDER if outcomes.get(m)]
    cands = [c for c in gold if all(c in outcomes[m] for m in methods)] if common_only else sorted(gold)
    res: dict[str, dict] = {}
    for m in methods:
        n = len(cands) or 1
        h1 = h5 = mrr = wp_sum = wp_n = anchored = ok_anch = consist = 0.0
        for c in cands:
            o = outcomes[m].get(c)
            if o is None:
                continue
            g = gold[c]
            ranked = o["ranked"]
            if ranked and m not in ("B3", "B4"):
                pos = next((i for i, p in enumerate(ranked, 1) if p in g), None)
                h5 += pos is not None and pos <= 5
                mrr += 1 / pos if pos else 0
            if _correct(o["top1"], g):
                h1 += 1
            if o["top1"] is not None:
                wp_sum += max(wu_palmer(full, o["top1"], x) for x in g)
                wp_n += 1
            if o["anchored"]:
                anchored += 1
                ok_anch += _correct(o["top1"], g)
            if consistent_fn is not None and o["top1"] is not None:
                consist += bool(consistent_fn(o["top1"], o["sources"]))
        proposed = sum(1 for c in cands if outcomes[m][c]["top1"] is not None)
        res[m] = {
            "n": len(cands), "hits@1": h1 / n, "hits@5": (h5 / n) if m not in ("B3", "B4") else None,
            "mrr": (mrr / n) if m not in ("B3", "B4") else None,
            "wu_palmer": (wp_sum / wp_n) if wp_n else 0.0,
            "coverage": anchored / n, "precision": (ok_anch / anchored) if anchored else None,
            "expert_rate": 1 - anchored / n,
            "consistency_rate": (consist / proposed) if (consistent_fn is not None and proposed) else None,
        }
    return res


def duplicate_rate(validation: list[dict], method: str = "B2", iteration: int = 0,
                   eval_set: str | None = None) -> dict:
    """Cate propuneri sunt `duplicate_of` (concepte 'noi' care existau deja sub alt nume)."""
    vs = [v for v in validation if v["method"] == method and v["iteration"] == iteration
          and (eval_set is None or v["eval_set"] == eval_set)]
    d = sum(v["verdict"] == "duplicate_of" for v in vs)
    return {"n": len(vs), "n_duplicate": d, "duplicate_rate": d / len(vs) if vs else 0.0}


def verdict_breakdown(validation: list[dict], method: str, iteration: int | None = None) -> dict[str, int]:
    cnt: dict[str, int] = defaultdict(int)
    for v in validation:
        if v["method"] == method and (iteration is None or v["iteration"] == iteration):
            cnt[v["violated_axiom"] or v["verdict"]] += 1
    return dict(cnt)


# ------------------------------------------------------------------ statistica
def mcnemar(outcomes: dict, gold: dict[str, list[str]], a: str, b: str) -> dict:
    """McNemar pe 'top-1 corect' (refuzul = gresit), pe candidatii comuni. Test exact (binomial) daca
    b+c < 25, altfel chi^2 cu corectie de continuitate."""
    x = y = 0
    for c, g in gold.items():
        if c in outcomes[a] and c in outcomes[b]:
            ca, cb = _correct(outcomes[a][c]["top1"], g), _correct(outcomes[b][c]["top1"], g)
            x += ca and not cb
            y += cb and not ca
    n = x + y
    if n == 0:
        return {"a_only": x, "b_only": y, "p_value": 1.0}
    if n < 25:
        k = min(x, y)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    else:
        chi = (abs(x - y) - 1) ** 2 / n
        p = math.erfc(math.sqrt(chi / 2))
    return {"a_only": x, "b_only": y, "p_value": p}


def cohen_kappa(a: list, b: list) -> float:
    """Acord intre doi adnotatori pe etichete discrete."""
    if len(a) != len(b) or not a:
        raise ValueError("liste de aceeasi lungime, nevide")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    labs = set(a) | set(b)
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


# ------------------------------------------------------------------ analiza erorilor
def error_cases(outcomes: dict, gold: dict[str, list[str]], labels: dict[str, str], limit: int = 5) -> dict[str, list[dict]]:
    """Exemple concrete pentru paper. Fiecare caz: candidat, ce a propus AI-ul, gold, verdict/motiv."""
    cases: dict[str, list[dict]] = {k: [] for k in
                                    ("corrected_by_loop", "loop_exhausted", "wrong_but_accepted",
                                     "validator_false_reject", "ai_error_caught")}
    lab = lambda p: labels.get(p, p) if p else None            # noqa: E731
    for c, g in gold.items():
        b2, b3, b4 = (outcomes[m].get(c) for m in ("B2", "B3", "B4"))
        if not (b2 and b3):
            continue
        base = {"candidate": b2["label"], "gold": [lab(x) for x in g], "b2_parent": lab(b2["top1"]),
                "b3_verdict": b3["verdict"], "reason": b3["explanation"]}
        if b4:
            base |= {"b4_parent": lab(b4["top1"]), "b4_iterations": b4["iteration"]}
        b2_ok, b4_ok = _correct(b2["top1"], g), bool(b4) and _correct(b4["top1"], g)
        if b3["verdict"] == "rejected" and b2_ok:
            cases["validator_false_reject"].append(base)
        if b3["verdict"] == "rejected" and not b2_ok:
            cases["ai_error_caught"].append(base)
        if b4:
            if not b2_ok and b4_ok:
                cases["corrected_by_loop"].append(base)
            if b3["verdict"] == "rejected" and not b4["anchored"]:
                cases["loop_exhausted"].append(base)
            if b4["anchored"] and not b4_ok:
                cases["wrong_but_accepted"].append(base)
    return {k: v[:limit] for k, v in cases.items()}


# ------------------------------------------------------------------ evaluare manuala (S7, cu Oana)
def manual_eval_items(anchoring: list[dict], n: int = 50, seed: int = 2026,
                      eval_set: str = "novel", method: str = "B2") -> list[dict]:
    """Esantion reproductibil de n noțiuni `novel` cu propunerea lor (rank 1). Aceleasi 50 pentru ambii
    adnotatori; fiecare completeaza separat: is_cs_concept (0/1) si parent_correct (0/1)."""
    props = {r["candidate_id"]: r for r in anchoring
             if r["eval_set"] == eval_set and r["method"] == method and r["rank"] == 1 and r["iteration"] == 0
             and r["parent_id"] is not None}
    ids = sorted(props)
    random.Random(seed).shuffle(ids)
    return [{"candidate_id": c, "label": props[c]["label"], "proposed_parent": props[c]["parent_id"],
             "example_context": (props[c]["contexts"] or [""])[0], "is_cs_concept": "", "parent_correct": ""}
            for c in ids[:n]]
