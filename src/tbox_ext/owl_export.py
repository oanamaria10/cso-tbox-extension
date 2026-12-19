"""CSO -> OWL si verificare cu reasoner (Membrul B).

    A superTopicOf B      ->  B rdfs:subClassOf A          (fiecare noțiune = o clasa OWL)
    sinonime (relatedEquivalent / preferentialEquivalent)
                          ->  DECIZIE D12: NU clase echivalente, ci `skos:altLabel` pe clasa preferata.
    perechi de ramuri disjuncte (branches.py) -> owl:AllDisjointClasses

Reasoner: HermiT prin owlready2 (cere Java). Daca Java lipseste, `find_unsatisfiable` cade pe o
verificare echivalenta in Python (suficienta pentru axiomele noastre: subsumare + disjunctie)
si spune clar ce backend a rulat. NU pretindeti "verificat cu HermiT" in paper daca a rulat `python`.
"""
from __future__ import annotations

import shutil
import subprocess
from typing import Iterable
from urllib.parse import quote

from .branches import BranchModel
from .cso import Taxonomy

BASE_IRI = "http://example.org/cso-tbox-ext/"


def _safe(name: str) -> str:
    """Nume de clasa valid in IRI (ex. 'c++' sau 'c#' nu pot aparea direct)."""
    return quote(name, safe="-_.~")


def java_available() -> bool:
    if not shutil.which("java"):
        return False
    try:
        return subprocess.run(["java", "-version"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def build_ontology(tx: Taxonomy, disjoint_pairs: Iterable[tuple[str, str]] = (),
                   extra_classes: dict[str, list[str]] | None = None, iri: str = BASE_IRI + "tbox.owl"):
    """Construieste ontologia owlready2 din taxonomie.

    `extra_classes`: {clasa_noua: [superclase...]} = candidatii propusi (t ⊑ p si t ⊑ dovada).
    Intoarce (onto, {topic_id: clasa}). Foloseste un World separat: nu polueaza `default_world`.
    """
    from owlready2 import AllDisjoint, AnnotationProperty, Thing, World, types

    world = World()
    onto = world.get_ontology(iri)
    cls: dict[str, object] = {}
    with onto:
        class altLabel(AnnotationProperty):
            pass

        for t in tx.topics:
            cls[t] = types.new_class(_safe(t), (Thing,))
            cls[t].label = [tx.labels[t]]
        for t in tx.topics:
            parents = [cls[p] for p in sorted(tx.parents.get(t, ())) if p in cls]
            if parents:
                cls[t].is_a = parents
        for t, syns in tx.equivalents.items():                        # D12: sinonim = eticheta alternativa
            if t in cls:
                cls[t].altLabel = [tx.labels[s] for s in sorted(syns) if s in tx.labels]
        for a, b in disjoint_pairs:
            if a in cls and b in cls:
                AllDisjoint([cls[a], cls[b]])
        for new, supers in (extra_classes or {}).items():
            c = types.new_class(_safe(new), (Thing,))
            c.is_a = [cls[s] for s in supers if s in cls] or [Thing]
            cls[new] = c
    return onto, cls


def save_owl(onto, path: str) -> None:
    onto.save(file=path, format="rdfxml")


def _unsat_python(tx: Taxonomy, disjoint_pairs: Iterable[tuple[str, str]],
                  extra: dict[str, list[str]]) -> list[str]:
    """O clasa C e nesatisfiabila daca strabunii ei (inclusiv ea) contin doua clase disjuncte."""
    dis = {frozenset(p) for p in disjoint_pairs}
    out = []
    for new, supers in extra.items():
        anc = set(supers)
        for s in supers:
            anc |= tx.ancestors(s)
        ancl = sorted(anc)
        if any(frozenset((a, b)) in dis for i, a in enumerate(ancl) for b in ancl[i + 1:]):
            out.append(new)
    for t in tx.topics:                                               # si clasele existente (audit al ontologiei)
        anc = tx.ancestors(t) | {t}
        ancl = sorted(anc)
        if any(frozenset((a, b)) in dis for i, a in enumerate(ancl) for b in ancl[i + 1:]):
            out.append(t)
    return sorted(set(out))


def find_unsatisfiable(tx: Taxonomy, model: BranchModel | None = None,
                       extra_classes: dict[str, list[str]] | None = None,
                       backend: str = "auto") -> dict:
    """Clasele nesatisfiabile dupa adaugarea `extra_classes`.

    backend: 'hermit' (cere Java), 'python', sau 'auto' (hermit daca exista Java, altfel python).
    Intoarce {'backend', 'consistent', 'unsatisfiable': [...]}. `consistent` = ontologia nu e
    globala inconsistenta (clasele nesatisfiabile NU o fac inconsistenta, dar sunt contradictii).
    """
    pairs = model.pairs() if model else []
    extra = extra_classes or {}
    use_hermit = backend == "hermit" or (backend == "auto" and java_available())
    if use_hermit:
        from owlready2 import OwlReadyInconsistentOntologyError, sync_reasoner_hermit
        onto, _ = build_ontology(tx, pairs, extra)
        try:
            with onto:
                sync_reasoner_hermit(onto.world, infer_property_values=False)
        except OwlReadyInconsistentOntologyError:
            return {"backend": "hermit", "consistent": False, "unsatisfiable": []}
        unsat = sorted(str(c.name) for c in onto.world.inconsistent_classes())
        from urllib.parse import unquote
        return {"backend": "hermit", "consistent": True, "unsatisfiable": sorted(unquote(u) for u in unsat)}
    return {"backend": "python", "consistent": True, "unsatisfiable": _unsat_python(tx, pairs, extra)}


def structural_report(tx: Taxonomy) -> dict:
    """Controale simple inaintea reasoner-ului: cicluri, clase fara parinte, radacini."""
    color: dict[str, int] = {}
    cyc: list[str] = []

    def dfs(start: str) -> None:
        stack = [(start, iter(sorted(tx.children.get(start, ()))))]
        color[start] = 1
        while stack:
            u, it = stack[-1]
            for v in it:
                if color.get(v, 0) == 0:
                    color[v] = 1
                    stack.append((v, iter(sorted(tx.children.get(v, ())))))
                    break
                if color[v] == 1:
                    cyc.append(f"{u}->{v}")
            else:
                color[u] = 2
                stack.pop()

    for t in tx.topics:
        if color.get(t, 0) == 0:
            dfs(t)
    return {"n_classes": len(tx.labels), "n_roots": len(tx.roots()), "cycles": cyc,
            "n_isolated": sum(1 for t in tx.labels if not tx.parents.get(t) and not tx.children.get(t))}
