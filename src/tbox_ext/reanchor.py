"""Bucla inchisa (B4): propunere respinsa -> motivul revine la LLM -> propunere noua.

Fluxul pe iteratii (orchestrat de ADF, activitatea Until):
    it=0  A scrie propunerile B4 (identice cu B2)      -> silver.anchoring_candidates
          B valideaza                                   -> gold.validation_results
    it=1  A citeste respingerile de la it=0, exclude parintii interzisi,
          ii da LLM-ului motivele si cere o noua alegere -> silver.anchoring_candidates
          B valideaza din nou ...
    se opreste cand nu mai sunt respingeri sau s-a atins max_reanchor_iterations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .anchoring import exclude
from .rerank import ChatLLM, RerankResult, rerank


@dataclass
class History:
    """Ce s-a intamplat pana acum cu un candidat in B4."""
    candidate_id: str
    forbidden: set[str]
    feedback: list[str]
    last_iteration: int
    last_verdict: str


def build_histories(validation_rows: Iterable[dict], parent_label: Callable[[str], str]) -> dict[str, History]:
    """Din randurile gold.validation_results (method == 'B4') construieste istoricul per candidat."""
    hist: dict[str, History] = {}
    for r in sorted(validation_rows, key=lambda r: (r["candidate_id"], r["iteration"])):
        if r["method"] != "B4":
            continue
        h = hist.setdefault(r["candidate_id"], History(r["candidate_id"], set(), [], -1, ""))
        h.last_iteration = r["iteration"]
        h.last_verdict = r["verdict"]
        if r["verdict"] == "rejected":
            h.forbidden.add(r["parent_id"])
            h.forbidden.update(r.get("forbidden_parents") or [])
            reason = r.get("explanation") or r.get("violated_axiom") or "violates the ontology"
            h.feedback.append(f"parent '{parent_label(r['parent_id'])}' rejected: {reason}"[:300])
    return hist


def needs_reanchoring(h: History, current_iteration: int) -> bool:
    """Re-ancoram doar candidatii respinsi chiar la iteratia anterioara."""
    return h.last_verdict == "rejected" and h.last_iteration == current_iteration - 1


def reanchor_one(llm: ChatLLM, label: str, contexts: Sequence[str],
                 options: Sequence[tuple[str, float]], option_text: Callable[[str], tuple[str, str]],
                 history: History) -> RerankResult:
    """O noua propunere pentru un candidat respins. Optiunile interzise sunt scoase INAINTE de LLM,
    deci LLM-ul nu poate repeta o alegere deja respinsa."""
    remaining = exclude(list(options), history.forbidden)
    texts = [option_text(p) for p, _ in remaining]
    return rerank(llm, label, contexts, remaining, texts, feedback=history.feedback[-3:])
