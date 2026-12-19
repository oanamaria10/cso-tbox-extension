from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from .cso import Taxonomy


def descendants(tx: Taxonomy, t: str) -> set[str]:
    seen = {t}
    q = deque([t])
    while q:
        u = q.popleft()
        for c in tx.children.get(u, ()):
            if c not in seen:
                seen.add(c)
                q.append(c)
    return seen


@dataclass
class BranchModel:
    tx: Taxonomy
    branches: dict[str, frozenset[str]]
    disjoint: frozenset[frozenset[str]]

    def are_disjoint(self, a: str, b: str) -> bool:
        return frozenset((a, b)) in self.disjoint

    def branches_of(self, node: str) -> list[str]:
        anc = self.tx.ancestors(node) | {node}
        depth = self.tx.depths_cache()
        return sorted((b for b in anc if b in self.branches), key=lambda b: (-depth.get(b, 0), b))

    def pairs(self) -> list[tuple[str, str]]:
        return sorted(tuple(sorted(p)) for p in self.disjoint)


def build_branch_model(tbox: Taxonomy, max_depth: int = 3, min_size: int = 30,
                       max_overlap: int = 0) -> BranchModel:
    depth = tbox.depths_cache()
    branches: dict[str, frozenset[str]] = {}
    for t in tbox.topics:
        if 1 <= depth[t] <= max_depth and tbox.children.get(t):
            d = descendants(tbox, t)
            if len(d) >= min_size:
                branches[t] = frozenset(d)
    names = sorted(branches)
    disj: set[frozenset[str]] = set()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if len(branches[a] & branches[b]) <= max_overlap:
                disj.add(frozenset((a, b)))
    return BranchModel(tbox, branches, frozenset(disj))


@dataclass
class Evidence:
    category: str
    topic: str
    n_papers: int
    share: float


def primary_category(categories: str | list[str] | None) -> str | None:
    if not categories:
        return None
    if isinstance(categories, str):
        categories = categories.split()
    return categories[0] if categories else None


def paper_evidence(sources: list[str] | None, paper_primary: dict[str, str],
                   category_map: dict[str, str | None], min_papers: int = 3,
                   min_share: float = 0.6) -> Evidence | None:
    ids = {s for s in (sources or []) if s in paper_primary}
    if len(ids) < min_papers:
        return None
    cnt = Counter(paper_primary[i] for i in ids)
    cat, k = cnt.most_common(1)[0]
    topic = category_map.get(cat)
    if topic is None or k / len(ids) < min_share:
        return None
    return Evidence(cat, topic, len(ids), k / len(ids))


def unsat_reason(model: BranchModel, parent: str, evidence_topic: str) -> tuple[str, str] | None:
    for x in model.branches_of(parent):
        for z in model.branches_of(evidence_topic):
            if model.are_disjoint(x, z):
                return x, z
    return None
