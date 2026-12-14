"""Pipeline-ul Membrului A, cap-coada, intr-un singur proces (varianta locala).

Notebook-urile Databricks fac exact aceiasi pasi, dar distribuit (Spark) si cu Azure OpenAI.
Aceasta varianta exista pentru: (1) teste locale, (2) a intelege logica intr-un singur loc,
(3) depanare pe esantioane mici.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .anchoring import BELOW_TAU, ClassIndex, LexicalAnchorer, apply_tau, embedding_topk
from .candidates import candidate_id, candidate_text, count_doc_freq, pick_contexts, select_candidates
from .cso import Taxonomy
from .embeddings import Embedder
from .interface import anchoring_row
from .reanchor import build_histories, needs_reanchoring, reanchor_one
from .rerank import ChatLLM, RerankResult, rerank
from .text import find_term_sentences, normalize_term


@dataclass
class CandidateSet:
    eval_set: str
    ids: list[str]
    labels: list[str]
    contexts: list[list[str]]
    gold_parents: dict[str, list[str]] = field(default_factory=dict)  # doar pentru holdout_oracle


def build_class_index(tbox80: Taxonomy, embedder: Embedder) -> ClassIndex:
    ids = tbox80.topics
    labels = [tbox80.labels[t] for t in ids]
    vecs = embedder.embed([tbox80.class_text(t) for t in ids])
    nch = [len(tbox80.children.get(t, ())) for t in ids]
    return ClassIndex(ids, labels, vecs, nch)


def discovered_candidates(abstracts: list[str], tbox80: Taxonomy, min_doc_freq: int,
                          max_candidates: int, k_ctx: int = 5) -> CandidateSet:
    df = count_doc_freq(abstracts)
    rows = select_candidates(df, tbox80.normalized_label_index(), min_doc_freq, max_candidates)
    terms = {r["label"] for r in rows}
    pairs = (p for a in abstracts for p in find_term_sentences(a, terms))
    ctx = pick_contexts(pairs, k=k_ctx)
    return CandidateSet("discovered", [r["candidate_id"] for r in rows], [r["label"] for r in rows],
                        [ctx.get(r["label"], []) for r in rows])


def holdout_oracle_candidates(abstracts: list[str], full: Taxonomy, gold: dict[str, list[str]],
                              min_contexts: int = 1, k_ctx: int = 5) -> CandidateSet:
    """Setul 'oracle': conceptele ascunse, cu contexte din corpus. Masoara ancorarea separat de descoperire."""
    norm = {normalize_term(full.labels[t]): t for t in gold}
    pairs = (p for a in abstracts for p in find_term_sentences(a, set(norm)))
    ctx = pick_contexts(pairs, k=k_ctx)
    ids, labels, ctxs, gp = [], [], [], {}
    for n, t in sorted(norm.items()):
        c = ctx.get(n, [])
        if len(c) < min_contexts:
            continue
        cid = candidate_id(n)
        ids.append(cid), labels.append(n), ctxs.append(c)
        gp[cid] = gold[t]
    return CandidateSet("holdout_oracle", ids, labels, ctxs, gp)


def anchor_all(cs: CandidateSet, tbox80: Taxonomy, classes: ClassIndex, embedder: Embedder,
               llm: ChatLLM, run_id: str, top_k: int = 10, tau: float | None = None) -> list[dict]:
    """B0, B1, B2 si B4 (iteratia 0, identica cu B2) pentru un set de candidati."""
    rows: list[dict] = []
    lex = LexicalAnchorer(classes)
    vecs = embedder.embed([candidate_text(l, c) for l, c in zip(cs.labels, cs.contexts)]) \
        if cs.ids else np.zeros((0, classes.vectors.shape[1]))
    emb = embedding_topk(vecs, classes, top_k) if cs.ids else []

    def opt_text(p: str) -> tuple[str, str]:
        return tbox80.labels[p], " > ".join(tbox80.path_to_root(p))

    for i, cid in enumerate(cs.ids):
        common = dict(run_id=run_id, eval_set=cs.eval_set, candidate_id=cid,
                      label=cs.labels[i], contexts=cs.contexts[i], iteration=0)
        for r, (p, s) in enumerate(lex.topk(cs.labels[i], top_k), 1):
            rows.append(anchoring_row(**common, method="B0", rank=r, parent_id=p, score=s))
        for r, (p, s) in enumerate(emb[i], 1):
            rows.append(anchoring_row(**common, method="B1", rank=r, parent_id=p, score=s))
        opts = apply_tau(emb[i], tau)               # alpha_{k,tau} din Cursul 8
        if opts:
            rr = rerank(llm, cs.labels[i], cs.contexts[i], opts, [opt_text(p) for p, _ in opts])
        else:
            rr = RerankResult([(None, 0.0)], BELOW_TAU, None, True)
        for m in ("B2", "B4"):
            for r, (p, s) in enumerate(rr.ordered, 1):
                rows.append(anchoring_row(**common, method=m, rank=r, parent_id=p, score=s,
                                          llm_justification=rr.justification if r == 1 else None))
    return rows


def reanchor_iteration(iteration: int, anchoring_rows: list[dict], validation_rows: list[dict],
                       tbox80: Taxonomy, llm: ChatLLM, run_id: str, tau: float | None = None) -> list[dict]:
    """O iteratie a buclei B4. Optiunile vin din top-k-ul B1 (embeddings) al aceluiasi candidat."""
    hist = build_histories(validation_rows, lambda p: tbox80.labels.get(p, p))
    by_cand: dict[str, list[dict]] = {}
    for r in anchoring_rows:
        if r["method"] == "B1":
            by_cand.setdefault(r["candidate_id"], []).append(r)
    out = []
    for cid, h in hist.items():
        if not needs_reanchoring(h, iteration) or cid not in by_cand:
            continue
        b1 = sorted(by_cand[cid], key=lambda r: r["rank"])
        options = apply_tau([(r["parent_id"], r["score"]) for r in b1], tau)
        first = b1[0]
        rr = reanchor_one(llm, first["label"], first["contexts"], options,
                          lambda p: (tbox80.labels[p], " > ".join(tbox80.path_to_root(p))), h)
        for rank, (p, s) in enumerate(rr.ordered, 1):
            out.append(anchoring_row(run_id=run_id, eval_set=first["eval_set"], candidate_id=cid,
                                     label=first["label"], contexts=first["contexts"], method="B4",
                                     iteration=iteration, rank=rank, parent_id=p, score=s,
                                     llm_justification=rr.justification if rank == 1 else None))
    return out


def closed_loop(anchoring_rows: list[dict], validate: Callable[[Iterable[dict]], list[dict]],
                tbox80: Taxonomy, llm: ChatLLM, run_id: str, max_iterations: int = 2,
                tau: float | None = None) -> tuple[list[dict], list[dict]]:
    """Bucla completa local. In Azure, fiecare pas e un notebook, iar ADF (Until) face bucla."""
    rows = list(anchoring_rows)
    validations = validate([r for r in rows if r["method"] in ("B2", "B4")])
    for it in range(1, max_iterations + 1):
        new = reanchor_iteration(it, rows, validations, tbox80, llm, run_id, tau)
        if not new:
            break
        rows += new
        validations += validate(new)
    return rows, validations
