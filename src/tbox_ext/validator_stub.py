"""VALIDATOR SURROGAT, doar pentru ca Membrul A sa poata testa bucla inainte ca Membrul B
sa livreze validatorul real (OWL + reasoner). Nu e stratul simbolic al proiectului!

Respecta exact interfata gold.validation_results, deci inlocuirea lui e transparenta.
Reguli de jucarie:
  R0 no_parent     : LLM-ul a raspuns "none"            -> nu se scrie verdict (nu exista parinte)
  R1 duplicate     : eticheta candidatului exista deja   -> duplicate_of
  R2 too_generic   : parintele propus e o radacina       -> rejected
"""
from __future__ import annotations

from typing import Iterable

from .cso import Taxonomy
from .interface import validation_row
from .text import normalize_term


def validate_stub(rows: Iterable[dict], tbox: Taxonomy) -> list[dict]:
    index = tbox.normalized_label_index()
    depth = tbox.depths_cache()
    out = []
    for r in rows:
        if r["rank"] != 1 or r["parent_id"] is None:
            continue
        base = dict(run_id=r["run_id"], eval_set=r["eval_set"], candidate_id=r["candidate_id"],
                    method=r["method"], iteration=r["iteration"], parent_id=r["parent_id"])
        dup = index.get(normalize_term(r["label"]))
        if dup:
            out.append(validation_row(**base, verdict="duplicate_of", duplicate_of=dup,
                                      violated_axiom="R1_duplicate",
                                      explanation=f"'{r['label']}' already exists as {dup}"))
        elif depth.get(r["parent_id"], -1) == 0:
            out.append(validation_row(**base, verdict="rejected", violated_axiom="R2_too_generic",
                                      explanation="the parent is a root topic; choose a more specific parent",
                                      forbidden_parents=[r["parent_id"]]))
        else:
            out.append(validation_row(**base, verdict="accepted"))
    return out
