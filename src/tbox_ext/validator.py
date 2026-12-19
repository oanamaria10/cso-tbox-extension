from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from .branches import (BranchModel, Evidence, build_branch_model, descendants, paper_evidence,
                       unsat_reason)
from .cso import Taxonomy
from .interface import validation_row
from .z3_check import check_anchoring, z3_available
from .text import normalize_term

HARD_AXIOMS = ("R0_unknown_parent", "R4_disjoint_branches")


DEFAULT_CATEGORY_MAP: dict[str, str | None] = {
    "cs.CV": "computer_vision", "cs.CL": "natural_language_processing",
    "cs.IR": "information_retrieval", "cs.DB": "databases", "cs.DC": "distributed_systems",
    "cs.SE": "software_engineering", "cs.AI": None, "cs.LG": None,
}


@dataclass
class ValidatorConfig:
    min_parent_depth: int = 2
    specificity_margin: float = 0.03
    min_evidence_papers: int = 3
    min_evidence_share: float = 0.6
    branch_max_depth: int = 3
    branch_min_size: int = 30
    branch_max_overlap: int = 0
    rules: tuple[str, ...] = ("R1", "R2", "R4", "R3")
    use_z3: bool = False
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
        self.acronyms = {a: next(iter(ts)) for a, ts in acr.items() if len(ts) == 1}

        self.cat_map = {c: t for c, t in self.cfg.category_map.items() if t is None or t in tbox80.labels}
        self.z3_active = bool(self.cfg.use_z3 and z3_available())
        self.z3_stats = {"checked": 0, "agree": 0, "disagree": 0}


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
        if parent not in self.tx.labels:
            return {"axiom": "R0_unknown_parent", "explanation": f"parent '{parent}' is not in the ontology",
                    "branch": None}
        ev = self.evidence(sources)
        if ev is None:
            return None
        bad = unsat_reason(self.model, parent, ev.topic)
        z3_note = ""
        if self.z3_active:
            res = check_anchoring(self.model, parent, ev.topic)
            self.z3_stats["checked"] += 1
            self.z3_stats["agree" if (not res.satisfiable) == (bad is not None) else "disagree"] += 1
            if res.satisfiable:
                return None
            bad = res.conflict_pair() or bad
            z3_note = f"; Z3: UNSAT, unsat core: {', '.join(res.core)}"
        if bad is None:
            return None
        x, z = bad
        lab = self.tx.labels
        k = round(ev.share * ev.n_papers)
        return {"axiom": "R4_disjoint_branches", "branch": x,
                "explanation": (f"parent '{lab[parent]}' is in branch '{lab[x]}', but the candidate appears mostly "
                                f"in {ev.category} papers ({k}/{ev.n_papers} source papers), related to "
                                f"'{lab[ev.topic]}' (branch '{lab[z]}'); the branches '{lab[x]}' and '{lab[z]}' "
                                f"are disjoint in the ontology{z3_note}")}

    def consistent(self, parent: str | None, sources: list[str] | None) -> bool:
        return parent is None or self.hard_violation(parent, sources) is None


    def validate(self, rows: Iterable[dict], b1_rows: Iterable[dict] = ()) -> list[dict]:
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
    vc = {k: v for k, v in member_b_cfg["validator"].items() if not k.startswith("_")}
    cat_map = vc.pop("category_map", DEFAULT_CATEGORY_MAP)
    vc["rules"] = tuple(vc.get("rules", ("R1", "R2", "R4", "R3")))
    return SymbolicValidator(tbox80, paper_primary, ValidatorConfig(**vc, category_map=cat_map))
