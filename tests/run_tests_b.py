"""Teste locale pentru partea Membrului B (OWL, holdout, validator, evaluare). Fara Spark, fara Azure:

    python sample_data/make_sample.py
    python tests/run_tests_b.py

Verifica CODUL pe taxonomia sintetica din sample_data. Cifrele afisate NU sunt rezultate experimentale.
Testul HermiT ruleaza doar daca exista Java (altfel e marcat SKIP, nu "trecut").
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbox_ext import evaluation as E                       # noqa: E402
from tbox_ext import interface as I                        # noqa: E402
from tbox_ext import rerank as R                           # noqa: E402
from tbox_ext.branches import build_branch_model, paper_evidence, primary_category  # noqa: E402
from tbox_ext.cso import Taxonomy, parse_triples_csv        # noqa: E402
from tbox_ext.embeddings import HashingEmbedder            # noqa: E402
from tbox_ext.holdout import make_holdout, verify_holdout  # noqa: E402
from tbox_ext.owl_export import (build_ontology, find_unsatisfiable, java_available,  # noqa: E402
                                 save_owl, structural_report)
from tbox_ext.pipeline import (anchor_all, build_class_index, closed_loop,  # noqa: E402
                               holdout_oracle_candidates)
from tbox_ext.text import clean_abstract                   # noqa: E402
from tbox_ext.validator import SymbolicValidator, ValidatorConfig, audit_on_gold  # noqa: E402

import json  # noqa: E402

PASSED, SKIPPED = [], []


def test(fn):
    if fn() == "skip":                      # un test sarit NU e un test trecut
        return fn
    PASSED.append(fn.__name__)
    return fn


def load_sample():
    tx = Taxonomy.from_triples(parse_triples_csv((ROOT / "sample_data/cso_sample.csv").read_text("utf-8")))
    papers = [json.loads(l) for l in (ROOT / "sample_data/arxiv_sample.jsonl").read_text("utf-8").splitlines()]
    return tx, [clean_abstract(p["abstract"]) for p in papers]


SMALL = ValidatorConfig(branch_max_depth=2, branch_min_size=2)       # taxonomia de test e mica


def row(cid="c1", label="vision transformer", method="B2", it=0, parent="deep_learning", rank=1, score=0.8,
        sources=None, eval_set="holdout_oracle"):
    ctx = ["x"] * len(sources) if sources else []
    return I.anchoring_row(run_id="t", eval_set=eval_set, candidate_id=cid, label=label, contexts=ctx,
                           method=method, iteration=it, rank=rank, parent_id=parent, score=score,
                           context_sources=list(sources) if sources else None)


# ------------------------------------------------------------------ holdout
@test
def test_holdout_official():
    tx, _ = load_sample()
    removed, rows = make_holdout(tx, fraction=0.3, seed=5, min_depth=2)
    assert rows and verify_holdout(tx, removed, rows, 0.3, 2) == []
    assert (removed, rows) == make_holdout(tx, fraction=0.3, seed=5, min_depth=2)       # reproductibil
    assert set(r["topic_id"] for r in rows) != set(r["topic_id"] for r in make_holdout(tx, 0.3, 6, 2)[1])
    assert set(rows[0]) == {"topic_id", "label", "depth", "gold_parents", "holdout_version"}
    tb80 = tx.without(removed)
    for r in rows:
        assert not tx.children.get(r["topic_id"])                                      # doar frunze
        assert r["topic_id"] not in tb80.labels
        assert r["gold_parents"] and all(p in tb80.labels for p in r["gold_parents"])
    # sinonimele pleaca impreuna: daca una din pereche e scoasa, si cealalta
    for a, b in (("recommendation_systems", "recommender_systems"), ("ontologies", "ontology")):
        assert (a in removed) == (b in removed)
    # contin 'verify' un detector real? o scurgere provocata trebuie prinsa
    leaked = [r for r in rows]
    bad = verify_holdout(tx, set(), leaked, 0.3, 2)
    assert bad


# ------------------------------------------------------------------ OWL + reasoner
@test
def test_owl_build_and_structure(tmp=ROOT / "sample_data" / "_tbox_test.owl"):
    tx, _ = load_sample()
    rep = structural_report(tx)
    assert rep["cycles"] == [] and rep["n_roots"] == 1
    model = build_branch_model(tx, 2, 2)
    onto, cls = build_ontology(tx, model.pairs())
    dl, ml = cls["deep_learning"], cls["machine_learning"]
    assert ml in dl.is_a                                          # A superTopicOf B  =>  B subClassOf A
    assert dl.label == ["deep learning"]
    save_owl(onto, str(tmp))
    assert tmp.exists() and tmp.stat().st_size > 0
    tmp.unlink()
    assert any("recommender" in s.lower() for s in
               (cls["recommendation_systems"].altLabel + cls["recommender_systems"].altLabel))   # D12: etichete alt.


@test
def test_branches_and_unsat_python():
    tx, _ = load_sample()
    m = build_branch_model(tx, 2, 2)
    assert m.are_disjoint("databases", "computer_vision") and m.are_disjoint("machine_learning", "computer_vision")
    assert not m.are_disjoint("artificial_intelligence", "machine_learning")        # imbricate: au descendenti comuni
    extra = {"cand_x": ["query_processing", "computer_vision"], "cand_ok": ["deep_learning", "artificial_intelligence"]}
    r = find_unsatisfiable(tx, m, extra, backend="python")
    assert r["backend"] == "python" and r["unsatisfiable"] == ["cand_x"]


@test
def test_hermit_agrees_with_python():
    if not java_available():
        SKIPPED.append("hermit (Java lipseste)")
        return "skip"
    tx, _ = load_sample()
    m = build_branch_model(tx, 2, 2)
    extra = {"cand_x": ["query_processing", "computer_vision"], "cand_ok": ["deep_learning", "artificial_intelligence"]}
    h = find_unsatisfiable(tx, m, extra, backend="hermit")
    p = find_unsatisfiable(tx, m, extra, backend="python")
    assert h["consistent"] and h["unsatisfiable"] == p["unsatisfiable"]


# ------------------------------------------------------------------ dovezi din articole
@test
def test_paper_evidence():
    prim = {f"p{i}": c for i, c in enumerate(["cs.CV"] * 4 + ["cs.LG"])}
    cmap = {"cs.CV": "computer_vision", "cs.LG": None}
    ev = paper_evidence([f"p{i}" for i in range(5)], prim, cmap, min_papers=3, min_share=0.6)
    assert ev and ev.topic == "computer_vision" and ev.n_papers == 5 and abs(ev.share - 0.8) < 1e-9
    assert paper_evidence(["p0", "p1"], prim, cmap, 3, 0.6) is None                  # prea putine articole
    assert paper_evidence(["p0", "p4", "p4"], prim, cmap, 2, 0.6) is None             # categorie fara ramura / sub prag
    assert paper_evidence(["necunoscut"] * 5, prim, cmap, 1, 0.5) is None
    assert primary_category("cs.CV cs.LG") == "cs.CV" and primary_category("") is None


# ------------------------------------------------------------------ validator, regula cu regula
@test
def test_validator_rules():
    tx, _ = load_sample()
    prim = {f"cv{i}": "cs.CV" for i in range(5)} | {f"db{i}": "cs.DB" for i in range(5)}
    v = SymbolicValidator(tx, prim, SMALL)
    cvs = [f"cv{i}" for i in range(5)]

    def one(r, b1=()):
        out = v.validate([r], b1)
        assert len(out) == 1
        for k in I.VALIDATION_COLUMNS:
            assert k in out[0]
        return out[0]

    ok = one(row(parent="deep_learning"))
    assert ok["verdict"] == "accepted"

    d = one(row(label="Recommendation Systems", parent="deep_learning"))
    assert d["verdict"] == "duplicate_of" and d["duplicate_of"] in ("recommendation_systems", "recommender_systems")
    assert one(row(label="multi agent reinforcement learning"))["verdict"] == "duplicate_of"   # ortografie
    assert one(row(label="gnn"))["duplicate_of"] == "graph_neural_networks"                    # acronim
    assert one(row(label="gnn"))["verdict"] == "duplicate_of"

    g = one(row(parent="artificial_intelligence"))
    assert g["verdict"] == "rejected" and g["violated_axiom"] == "R2_too_generic"
    assert g["forbidden_parents"] == ["artificial_intelligence"]

    u = one(row(parent="not_in_tbox"))
    assert u["verdict"] == "rejected" and u["violated_axiom"] == "R0_unknown_parent"

    # R4: candidat aparut aproape numai in articole cs.CV, propus sub o ramura de baze de date
    b1 = [row(method="B1", parent=p, rank=i + 1, score=s) for i, (p, s) in
          enumerate([("query_processing", .6), ("data_integration", .55), ("object_detection", .5)])]
    r4 = one(row(parent="query_processing", sources=cvs), b1)
    assert r4["verdict"] == "rejected" and r4["violated_axiom"] == "R4_disjoint_branches"
    assert "disjoint" in r4["explanation"] and "cs.CV" in r4["explanation"]
    assert set(r4["forbidden_parents"]) == {"query_processing", "data_integration"}   # toata ramura din optiuni
    # aceeasi propunere, dovada din articole de baze de date => nicio contradictie
    assert one(row(parent="query_processing", sources=[f"db{i}" for i in range(5)]), b1)["verdict"] == "accepted"
    # dovada insuficienta (2 articole) => regula nu se aplica (nu inventam contradictii)
    assert one(row(parent="query_processing", sources=cvs[:2]), b1)["verdict"] == "accepted"
    assert not v.consistent("query_processing", cvs) and v.consistent("object_detection", cvs)
    assert v.consistent(None, cvs)

    # R3: un descendent cu scor aproape egal
    b1 = [row(method="B1", parent="machine_learning", rank=1, score=0.80),
          row(method="B1", parent="deep_learning", rank=2, score=0.79)]
    r3 = one(row(parent="machine_learning"), b1)
    assert r3["verdict"] == "rejected" and r3["violated_axiom"] == "R3_not_most_specific"
    assert "deep learning" in r3["explanation"]
    far = [row(method="B1", parent="machine_learning", rank=1, score=0.80),
           row(method="B1", parent="deep_learning", rank=2, score=0.50)]
    assert one(row(parent="machine_learning"), far)["verdict"] == "accepted"

    # parent None (LLM a raspuns "none") nu produce verdict, ca in stub
    assert v.validate([row(parent=None)]) == []


@test
def test_audit_on_gold_flags_bad_rules():
    tx, _ = load_sample()
    prim = {f"cv{i}": "cs.CV" for i in range(5)}
    v = SymbolicValidator(tx, prim, SMALL)
    cvs = [f"cv{i}" for i in range(5)]
    b1 = [row(cid="g1", method="B1", parent="object_detection", rank=1, score=.9, sources=cvs),
          row(cid="g2", method="B1", parent="query_processing", rank=1, score=.9, sources=cvs)]
    rep = audit_on_gold(v, b1, {"g1": ["object_detection"], "g2": ["query_processing"]})
    assert rep["n_gold_pairs"] == 2 and rep["n_rejected"] == 1 and rep["by_axiom"] == {"R4_disjoint_branches": 1}


# ------------------------------------------------------------------ bucla cu validatorul real
@test
def test_closed_loop_with_real_validator():
    tx, abstracts = load_sample()
    removed, rows_h = make_holdout(tx, 0.3, 3, 2)
    gold = {r["topic_id"]: r["gold_parents"] for r in rows_h}
    tb80 = tx.without(removed)
    emb, llm = HashingEmbedder(dim=128), R.FakeLLM()
    classes = build_class_index(tb80, emb)
    oracle = holdout_oracle_candidates(abstracts, tx, gold)
    assert oracle.ids
    rows = anchor_all(oracle, tb80, classes, emb, llm, run_id="t")
    v = SymbolicValidator(tb80, {}, SMALL)
    b1 = [r for r in rows if r["method"] == "B1"]
    rows, vals = closed_loop(rows, lambda rs: v.validate(rs, b1), tb80, llm, "t", max_iterations=2)
    assert vals and all(x["verdict"] in I.VERDICTS for x in vals)
    rejected = {(x["candidate_id"], x["parent_id"]) for x in vals if x["verdict"] == "rejected"}
    later = {(r["candidate_id"], r["parent_id"]) for r in rows
             if r["method"] == "B4" and r["iteration"] > 0 and r["rank"] == 1}
    assert not (rejected & later)                            # parintele respins nu mai revine
    print("   [debug, date sintetice] verdicte: %s" % E.verdict_breakdown(vals, "B4"))


# ------------------------------------------------------------------ evaluare
@test
def test_metrics_wu_palmer_kappa_mcnemar():
    tx, _ = load_sample()
    assert E.wu_palmer(tx, "deep_learning", "deep_learning") == 1.0
    sib = E.wu_palmer(tx, "deep_learning", "reinforcement_learning")                 # lca = machine_learning (d=3)
    assert abs(sib - 2 * 3 / (4 + 4)) < 1e-9
    assert E.wu_palmer(tx, "deep_learning", "databases") < sib
    assert E.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert abs(E.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 1])) < 1e-9
    out = {"A": {f"c{i}": {"top1": "x" if i < 10 else None} for i in range(20)},
           "B": {f"c{i}": {"top1": None} for i in range(20)}}
    gold = {f"c{i}": ["x"] for i in range(20)}
    mc = E.mcnemar(out, gold, "A", "B")
    assert mc["a_only"] == 10 and mc["b_only"] == 0 and mc["p_value"] < 0.01
    assert E.mcnemar(out, gold, "B", "B")["p_value"] == 1.0


@test
def test_evaluation_on_handmade_case():
    tx, _ = load_sample()
    gold = {"c1": ["deep_learning"], "c2": ["clustering"], "c3": ["object_detection"]}
    lab = {"c1": "alpha", "c2": "beta", "c3": "gamma"}
    A = []

    def add(m, c, it, ranked):
        for i, (p, s) in enumerate(ranked, 1):
            A.append(I.anchoring_row(run_id="t", eval_set="holdout_oracle", candidate_id=c, label=lab[c], contexts=[],
                                     method=m, iteration=it, rank=i, parent_id=p, score=s))
    ml_dl = [("machine_learning", .9), ("deep_learning", .8)]
    ul_cl = [("unsupervised_learning", .9), ("clustering", .8)]
    for c, b1 in (("c1", ml_dl), ("c2", ul_cl), ("c3", [("object_detection", .9)])):
        add("B0", c, 0, b1), add("B1", c, 0, b1)
    b2 = {"c1": [("deep_learning", 1.0), ("machine_learning", .5)], "c2": ul_cl, "c3": [("object_detection", 1.0)]}
    for c, rk in b2.items():
        add("B2", c, 0, rk), add("B4", c, 0, rk)
    add("B4", "c2", 1, [("clustering", 1.0)])
    add("B4", "c3", 1, [("image_segmentation", 1.0)])

    def val(m, c, it, p, verdict, ax=None, ex=None):
        return I.validation_row(run_id="t", eval_set="holdout_oracle", candidate_id=c, method=m, iteration=it,
                                parent_id=p, verdict=verdict, violated_axiom=ax, explanation=ex)
    V = []
    for m in ("B2", "B4"):
        V += [val(m, "c1", 0, "deep_learning", "accepted"),
              val(m, "c2", 0, "unsupervised_learning", "rejected", "R3_not_most_specific", "prefer clustering"),
              val(m, "c3", 0, "object_detection", "rejected", "R4_disjoint_branches", "wrongly rejected")]
    V += [val("B4", "c2", 1, "clustering", "accepted"), val("B4", "c3", 1, "image_segmentation", "accepted")]

    out = E.build_outcomes(A, V)
    m = E.evaluate_methods(out, gold, tx)
    eq = lambda a, b: abs(a - b) < 1e-9                                         # noqa: E731
    assert eq(m["B0"]["hits@1"], 1 / 3) and eq(m["B1"]["hits@5"], 1.0) and eq(m["B1"]["mrr"], (.5 + .5 + 1) / 3)
    assert eq(m["B2"]["hits@1"], 2 / 3) and eq(m["B2"]["mrr"], (1 + .5 + 1) / 3)
    assert eq(m["B3"]["hits@1"], 1 / 3) and eq(m["B3"]["coverage"], 1 / 3) and eq(m["B3"]["precision"], 1.0)
    assert eq(m["B4"]["hits@1"], 2 / 3) and eq(m["B4"]["coverage"], 1.0) and eq(m["B4"]["precision"], 2 / 3)
    assert eq(m["B3"]["expert_rate"], 2 / 3) and m["B4"]["n"] == 3
    assert m["B4"]["coverage"] <= 1 and m["B4"]["n"] <= len(gold)                # B4 nu poate avea mai multe decat candidatii
    cases = E.error_cases(out, gold, tx.labels)
    assert [c["candidate"] for c in cases["corrected_by_loop"]] == ["beta"]
    assert [c["candidate"] for c in cases["validator_false_reject"]] == ["gamma"]
    assert [c["candidate"] for c in cases["wrong_but_accepted"]] == ["gamma"]
    assert [c["candidate"] for c in cases["ai_error_caught"]] == ["beta"]
    dup = E.duplicate_rate(V + [I.validation_row(run_id="t", eval_set="holdout_oracle", candidate_id="c9", method="B2",
                                                          iteration=0, parent_id="x", verdict="duplicate_of", duplicate_of="y")], "B2")
    assert dup["n_duplicate"] == 1 and dup["n"] == 4
    items = E.manual_eval_items([{**r, "eval_set": "novel", "contexts": ["ctx"]} for r in A if r["method"] == "B2"], n=2)
    assert len(items) == 2 and items == E.manual_eval_items(
        [{**r, "eval_set": "novel", "contexts": ["ctx"]} for r in A if r["method"] == "B2"], n=2)


if __name__ == "__main__":
    print("OK:", len(PASSED), "teste:", ", ".join(PASSED))
    for s in SKIPPED:
        print("SKIP:", s)
