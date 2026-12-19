from __future__ import annotations

from dataclasses import dataclass, field

from .branches import BranchModel

try:
    import z3
except ImportError:
    z3 = None


def z3_available() -> bool:
    return z3 is not None


@dataclass
class Z3Result:
    satisfiable: bool
    core: list[str] = field(default_factory=list)
    witness: dict[str, bool] = field(default_factory=dict)

    def conflict_pair(self) -> tuple[str, str] | None:
        for tag in self.core:
            if tag.startswith("disjoint:"):
                a, b = tag[len("disjoint:"):].split("|", 1)
                return a, b
        return None


def check_anchoring(model: BranchModel, parent: str, evidence_topic: str) -> Z3Result:
    if z3 is None:
        raise RuntimeError("z3-solver is not installed")
    parent_branches = model.branches_of(parent)
    evidence_branches = model.branches_of(evidence_topic)
    branch_var = {b: z3.Bool(f"branch:{b}") for b in set(parent_branches) | set(evidence_branches)}
    cand = z3.Bool("candidate")
    par = z3.Bool(f"parent:{parent}")
    evi = z3.Bool(f"evidence:{evidence_topic}")

    s = z3.Solver()

    def add(formula, tag):
        s.assert_and_track(formula, z3.Bool(tag))

    add(cand, "candidate_exists")
    add(z3.Implies(cand, par), "candidate_under_parent")
    add(z3.Implies(cand, evi), "candidate_matches_evidence")
    for b in parent_branches:
        add(z3.Implies(par, branch_var[b]), f"parent_in:{b}")
    for b in evidence_branches:
        add(z3.Implies(evi, branch_var[b]), f"evidence_in:{b}")
    for x in parent_branches:
        for y in evidence_branches:
            if x != y and model.are_disjoint(x, y):
                add(z3.Not(z3.And(branch_var[x], branch_var[y])), f"disjoint:{x}|{y}")

    if s.check() == z3.sat:
        m = s.model()
        witness = {str(d): bool(m[d]) for d in m.decls()}
        return Z3Result(True, [], witness)
    return Z3Result(False, sorted(str(c) for c in s.unsat_core()), {})
