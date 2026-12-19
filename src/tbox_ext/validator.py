"""Validatorul simbolic REAL (Membrul B). Inlocuieste `validator_stub.validate_stub`, aceeasi interfata:
intra randuri `silver.anchoring_candidates` (rank=1), ies randuri `gold.validation_results`.

Un reasoner singur accepta aproape tot (Cursul 8: t ⊑ C* cu t nou e conservativ), deci verificarea
conteaza doar prin axiome care POT fi incalcate. Regulile, in ordinea aplicarii (prima incalcata decide):

  R0 unknown_parent       parintele nu exista in TBox-80                            -> rejected   [HARD]
  R1 duplicate            eticheta/sinonim/varianta ortografica/acronim exista deja -> duplicate_of
  R2 too_generic          parintele e radacina sau pe primul nivel                  -> rejected
  R4 disjoint_branches    parintele e intr-o ramura disjuncta de ramura dovezii     -> rejected   [HARD]
                          (dovada = categoria arXiv dominanta a articolelor-sursa)
  R3 not_most_specific    un descendent al parintelui, printre optiunile B1, se
                          potriveste la fel de bine                                 -> rejected

[HARD] = contradictie logica (clasa nesatisfiabila); R2/R3 sunt reguli de calitate a ontologiei.
`consistent(...)` foloseste doar regulile HARD (rata de consistenta din evaluare).
Numerotarea R4 inaintea R3 e doar istorica (R3 e cea mai slaba si se aplica ultima).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from .branches import (BranchModel, Evidence, build_branch_model, descendants, paper_evidence,
                       unsat_reason)
from .cso import Taxonomy
from .interface import validation_row
from .text import normalize_term

HARD_AXIOMS = ("R0_unknown_parent", "R4_disjoint_branches")

# Maparea categorie arXiv -> ramura CSO e o ipoteza explicita (se poate schimba din config).
# cs.AI si cs.LG sunt prea generale ca sa dea o dovada de ramura -> None (ignorate).
DEFAULT_CATEGORY_MAP: dict[str, str | None] = {
    "cs.CV": "computer_vision", "cs.CL": "natural_language_processing",
    "cs.IR": "information_retrieval", "cs.DB": "databases", "cs.DC": "distributed_systems",
    "cs.SE": "software_engineering", "cs.AI": None, "cs.LG": None,
}


@dataclass
class ValidatorConfig:
    min_parent_depth: int = 2          # R2: parintele trebuie sa fie la adancime >= 2
    specificity_margin: float = 0.03   # R3: un descendent cu scor >= scor(parinte) - margin il bate
    min_evidence_papers: int = 3       # R4: cate articole-sursa minim
    min_evidence_share: float = 0.6    # R4: ponderea categoriei dominante
    branch_max_depth: int = 3
    branch_min_size: int = 30
    branch_max_overlap: int = 0        # 0 = nicio clasa comuna (disjunctie stricta)
    rules: tuple[str, ...] = ("R1", "R2", "R4", "R3")
    category_map: dict = field(default_factory=lambda: dict(DEFAULT_CATEGORY_MAP))


def _acronym(label: str) -> str:
    toks = [t for t in re.split(r"[\s\-]+", normalize_term(label)) if t and t not in ("of", "and", "for")]
    return "".join(t[0] for t in toks) if len(toks) >= 2 else ""


def _squash(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", normalize_term(label))


class SymbolicValidator:
    def __init__(self, tbox80: Taxonomy, paper_primary: dict[str, str] | None = None,
                 cfg: ValidatorConfig | None = None):
        self.tx = tbox80
        self.cfg = cfg or ValidatorConfig()
        self.paper_primary = paper_primary or {}
        self.depth = tbox80.depths_cache()
        self.model: BranchModel = build_branch_model(
            tbox80, self.cfg.branch_max_depth, self.cfg.branch_min_size, self.cfg.branch_max_overlap)
        self.index = tbox80.normalized_label_index()
        self.squashed = {_squash(k): v for k, v in self.index.items()}
        acr: dict[str, set[str]] = defaultdict(set)
        for t, lab in tbox80.labels.items():
            a = _acronym(lab)
            if len(a) >= 3:
                acr[a].add(t)
        self.acronyms = {a: next(iter(ts)) for a, ts in acr.items() if len(ts) == 1}   # doar cele neambigue
        # categorii cu o ramura care nu exista in TBox-80 sunt ignorate (nu inventam dovezi)
        self.cat_map = {c: t for c, t in self.cfg.category_map.items() if t is None or t in tbox80.labels}

    # ------------------------------------------------------------ reguli individuale
    def duplicate_of(self, label: str) -> tuple[str, str] | None:
        n = normalize_term(label)
        if n in self.index:
            return self.index[n], "same label or synonym"
        s = _squash(label)
        if s and s in self.squashed:
            return self.squashed[s], "same label up to spelling/hyphenation"
        if label.strip().isupper() or " " not in label.strip():
            a = re.sub(r"[^a-z0-9]", "", label.lower())
            if a in self.acronyms:
                return self.acronyms[a], "acronym of an existing topic"
        return None

    def evidence(self, sources: list[str] | None) -> Evidence | None:
        return paper_evidence(sources, self.paper_primary, self.cat_map,
                              self.cfg.min_evidence_papers, self.cfg.min_evidence_share)

    def hard_violation(self, parent: str, sources: list[str] | None) -> dict | None:
        """R0 / R4: contradictii logice. Intoarce {'axiom','explanation','branch'} sau None."""
        if parent not in self.tx.labels:
            return {"axiom": "R0_unknown_parent", "explanation": f"parent '{parent}' is not in the ontology",
                    "branch": None}
        ev = self.evidence(sources)
        if ev is None:
            return None
        bad = unsat_reason(self.model, parent, ev.topic)
        if bad is None:
            return None
        x, z = bad
        lab = self.tx.labels
        k = round(ev.share * ev.n_papers)
        return {"axiom": "R4_disjoint_branches", "branch": x,
                "explanation": (f"parent '{lab[parent]}' is in branch '{lab[x]}', but the candidate appears mostly "
                                f"in {ev.category} papers ({k}/{ev.n_papers} source papers), related to "
                                f"'{lab[ev.topic]}' (branch '{lab[z]}'); the branches '{lab[x]}' and '{lab[z]}' "
                                "are disjoint in the ontology")}

    def consistent(self, parent: str | None, sources: list[str] | None) -> bool:
        """Adaugarea (candidat ⊑ parent) lasa ontologia fara contradictii HARD?"""
        return parent is None or self.hard_violation(parent, sources) is None

    # ------------------------------------------------------------ validare
    def validate(self, rows: Iterable[dict], b1_rows: Iterable[dict] = ()) -> list[dict]:
        """`rows`: propuneri (method B2/B4, rank=1). `b1_rows`: optiunile B1 ale acelorasi candidati
        (pentru R3 si pentru a lista parintii interzisi din aceeasi ramura)."""
        options: dict[str, dict[str, float]] = defaultdict(dict)
        for r in b1_rows:
            if r["method"] == "B1" and r["parent_id"] is not None and r["score"] is not None:
                options[r["candidate_id"]].setdefault(r["parent_id"], float(r["score"]))
        out = []
        for r in rows:
            if r["rank"] != 1 or r["parent_id"] is None:
                continue
            base = dict(run_id=r["run_id"], eval_set=r["eval_set"], candidate_id=r["candidate_id"],
                        method=r["method"], iteration=r["iteration"], parent_id=r["parent_id"])
            out.append(self._one(r, base, options.get(r["candidate_id"], {})))
        return out

    def _one(self, r: dict, base: dict, opts: dict[str, float]) -> dict:
        p, cfg, lab = r["parent_id"], self.cfg, self.tx.labels
        hv = self.hard_violation(p, r.get("context_sources"))
        if hv and hv["axiom"] == "R0_unknown_parent":
            return validation_row(**base, verdict="rejected", violated_axiom=hv["axiom"],
                                  explanation=hv["explanation"], forbidden_parents=[p])
        for rule in cfg.rules:
            if rule == "R1":
                d = self.duplicate_of(r["label"])
                if d:
                    return validation_row(**base, verdict="duplicate_of", duplicate_of=d[0],
                                          violated_axiom="R1_duplicate",
                                          explanation=f"'{r['label']}' already exists as '{lab[d[0]]}' ({d[1]})")
            elif rule == "R2" and self.depth.get(p, 99) < cfg.min_parent_depth:
                return validation_row(**base, verdict="rejected", violated_axiom="R2_too_generic",
                                      explanation=(f"parent '{lab[p]}' is too general (depth {self.depth.get(p)}); "
                                                   "choose a more specific parent"), forbidden_parents=[p])
            elif rule == "R4" and hv:
                branch_nodes = descendants(self.tx, hv["branch"]) if hv["branch"] else {p}
                forb = sorted({p} | {o for o in opts if o in branch_nodes})
                return validation_row(**base, verdict="rejected", violated_axiom=hv["axiom"],
                                      explanation=hv["explanation"], forbidden_parents=forb)
            elif rule == "R3" and p in opts:
                better = sorted(((s, o) for o, s in opts.items()
                                 if o != p and o in descendants(self.tx, p)
                                 and s >= opts[p] - cfg.specificity_margin), reverse=True)
                if better:
                    s, o = better[0]
                    return validation_row(**base, verdict="rejected", violated_axiom="R3_not_most_specific",
                                          explanation=(f"'{lab[o]}' is a more specific subtopic of '{lab[p]}' "
                                                       f"and fits equally well (similarity {s:.2f} vs {opts[p]:.2f}); "
                                                       f"prefer '{lab[o]}' or a deeper topic"),
                                          forbidden_parents=[p])
        return validation_row(**base, verdict="accepted")


def audit_on_gold(validator: SymbolicValidator, b1_rows: list[dict], gold: dict[str, list[str]]) -> dict:
    """Cat de des respinge validatorul parintele CORECT (gold)? E masura de 'solidete' a regulilor:
    o regula care respinge parinti corecti strica sistemul. Folosita la calibrarea pragurilor."""
    first: dict[str, dict] = {}
    for r in b1_rows:
        if r["method"] == "B1" and r["rank"] == 1 and r["candidate_id"] in gold:
            first[r["candidate_id"]] = r
    rows = []
    for cid, r in first.items():
        for gp in gold[cid]:
            rows.append({**r, "method": "B2", "parent_id": gp, "rank": 1})
    res = validator.validate(rows, b1_rows)
    by_axiom: dict[str, int] = defaultdict(int)
    for v in res:
        if v["verdict"] != "accepted":
            by_axiom[v["violated_axiom"]] += 1
    n = len(res)
    return {"n_gold_pairs": n, "n_rejected": sum(by_axiom.values()),
            "false_reject_rate": (sum(by_axiom.values()) / n) if n else 0.0, "by_axiom": dict(by_axiom)}


def validator_from_config(tbox80: Taxonomy, paper_primary: dict[str, str], member_b_cfg: dict) -> SymbolicValidator:
    """Construieste validatorul din sectiunea `member_b.validator` a config-ului (cheile `_comment` se ignora)."""
    vc = {k: v for k, v in member_b_cfg["validator"].items() if not k.startswith("_")}
    cat_map = vc.pop("category_map", DEFAULT_CATEGORY_MAP)
    vc["rules"] = tuple(vc.get("rules", ("R1", "R2", "R4", "R3")))
    return SymbolicValidator(tbox80, paper_primary, ValidatorConfig(**vc, category_map=cat_map))
