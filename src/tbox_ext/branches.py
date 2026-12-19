"""Ramuri mari ale CSO, perechi disjuncte si dovezi din articole (Membrul B, stratul simbolic).

Ideea (vezi docs/PENTRU_MEMBRUL_B.md, regula 4):
  1. Din ierarhie alegem "ramuri" = noduri de adancime <= branch_max_depth cu cel putin branch_min_size
     descendenti. Doua ramuri sunt DISJUNCTE daca nu au niciun descendent comun (axioma OWL DisjointClasses).
     Se calculeaza DOAR pe TBox-80 (altfel am folosi holdout-ul ca sa corectam predictiile).
  2. Din articolele din care vine un candidat (`context_sources`) aflam categoria arXiv dominanta
     (prima categorie = cea primara) si o legam de o ramura CSO printr-o mapare explicita (config).
  3. Candidatul t, propus sub parintele p, devine: t ⊑ p  si  t ⊑ Y (Y = ramura dovezii).
     Daca o ramura X a lui p este disjuncta de o ramura Z a lui Y, atunci t ⊑ X ⊓ Z ⊑ ⊥,
     adica t e nesatisfiabila: contradictie gasita de reasoner. Aceeasi concluzie o da si functia
     `unsat_reason` de mai jos (verificare in Python, fara Java), iar `owl_export.find_unsatisfiable`
     o poate confirma cu HermiT.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from .cso import Taxonomy


def descendants(tx: Taxonomy, t: str) -> set[str]:
    """t si toti descendentii lui (in cadrul `tx`)."""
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
    branches: dict[str, frozenset[str]]            # nod-ramura -> descendenti (inclusiv el)
    disjoint: frozenset[frozenset[str]]            # perechi {A, B} de ramuri disjuncte

    def are_disjoint(self, a: str, b: str) -> bool:
        return frozenset((a, b)) in self.disjoint

    def branches_of(self, node: str) -> list[str]:
        """Ramurile (noduri-ramura) care contin `node` (el insusi sau un strabun), cele mai adanci primele."""
        anc = self.tx.ancestors(node) | {node}
        depth = self.tx.depths_cache()
        return sorted((b for b in anc if b in self.branches), key=lambda b: (-depth.get(b, 0), b))

    def pairs(self) -> list[tuple[str, str]]:
        return sorted(tuple(sorted(p)) for p in self.disjoint)  # type: ignore[misc]


def build_branch_model(tbox: Taxonomy, max_depth: int = 3, min_size: int = 30,
                       max_overlap: int = 0) -> BranchModel:
    """Alege ramurile si perechile disjuncte. `max_overlap=0` = niciun descendent comun (strict)."""
    depth = tbox.depths_cache()
    branches: dict[str, frozenset[str]] = {}
    for t in tbox.topics:
        if 1 <= depth[t] <= max_depth and tbox.children.get(t):    # radacina (adancime 0) nu e o ramura utila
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


# ---------------------------------------------------------------- dovezi din articole
@dataclass
class Evidence:
    category: str            # categoria arXiv dominanta (ex. cs.CV)
    topic: str               # ramura CSO legata de ea
    n_papers: int            # cate articole-sursa distincte (cu categorie cunoscuta)
    share: float             # ponderea categoriei dominante


def primary_category(categories: str | list[str] | None) -> str | None:
    """Prima categorie din campul arXiv `categories` (cea primara)."""
    if not categories:
        return None
    if isinstance(categories, str):
        categories = categories.split()
    return categories[0] if categories else None


def paper_evidence(sources: list[str] | None, paper_primary: dict[str, str],
                   category_map: dict[str, str | None], min_papers: int = 3,
                   min_share: float = 0.6) -> Evidence | None:
    """Categoria dominanta a articolelor-sursa, daca e destul de clara si are o ramura CSO asociata."""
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
    """(ramura_parintelui, ramura_dovezii) daca t ⊑ parent si t ⊑ evidence_topic sunt contradictorii.
    Alege cele mai specifice ramuri ca motivul sa fie cat mai precis."""
    for x in model.branches_of(parent):
        for z in model.branches_of(evidence_topic):
            if model.are_disjoint(x, z):
                return x, z
    return None
