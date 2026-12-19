"""Teste locale pentru partea Membrului A. Ruleaza fara Azure si fara pytest:

    python sample_data/make_sample.py
    python tests/run_tests.py

Folosesc HashingEmbedder si FakeLLM: verifica CODUL (formate, logica, bucla), nu calitatea.
Cifrele afisate aici NU sunt rezultate experimentale.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbox_ext import candidates as C          # noqa: E402
from tbox_ext import interface as I           # noqa: E402
from tbox_ext import rerank as R              # noqa: E402
from tbox_ext.anchoring import ClassIndex, LexicalAnchorer  # noqa: E402
from tbox_ext.cso import Taxonomy, holdout_stub, parse_triples_csv  # noqa: E402
from tbox_ext.embeddings import HashingEmbedder, cosine_topk  # noqa: E402
from tbox_ext.pipeline import (anchor_all, build_class_index, closed_loop,  # noqa: E402
                               discovered_candidates, holdout_oracle_candidates)
from tbox_ext.text import clean_abstract, normalize_term, singularize  # noqa: E402
from tbox_ext.validator import SymbolicValidator, ValidatorConfig  # noqa: E402

import numpy as np  # noqa: E402

PASSED = []


def test(fn):
    fn()
    PASSED.append(fn.__name__)
    return fn


def load_sample():
    tx = Taxonomy.from_triples(parse_triples_csv((ROOT / "sample_data/cso_sample.csv").read_text("utf-8")))
    papers = [json.loads(l) for l in (ROOT / "sample_data/arxiv_sample.jsonl").read_text("utf-8").splitlines()]
    return tx, [clean_abstract(p["abstract"]) for p in papers]


@test
def test_text():
    assert singularize("networks") == "network"
    assert singularize("queries") == "query"
    assert singularize("analyses") == "analysis"
    assert singularize("processes") == "process"
    assert singularize("analysis") == "analysis"
    assert normalize_term("Graph_Neural_Networks") == "graph neural network"
    assert normalize_term("Large-Language Models") == "large-language model"
    assert clean_abstract("We use $x^2$ and \\cite{a} see https://x.y\n ok") == "We use and see ok"


@test
def test_cso_parse_and_hierarchy():
    tx, _ = load_sample()
    assert "deep_learning" in tx.children["machine_learning"]
    assert tx.roots() == ["computer_science"]
    d = tx.depths()
    assert d["computer_science"] == 0 and d["deep_learning"] == 3
    assert tx.labels["language_model"] == "language models"          # rdfs:label are prioritate
    assert "recommendation_systems" in tx.equivalence_class("recommender_systems")
    assert tx.path_to_root("deep_learning")[0] == "computer science"
    idx = tx.normalized_label_index()
    assert idx["recommendation system"] in ("recommendation_systems", "recommender_systems")


@test
def test_holdout_stub_no_leak():
    tx, _ = load_sample()
    removed, gold = holdout_stub(tx, fraction=0.3, seed=1, min_depth=2)
    assert gold and set(gold) <= removed
    tb80 = tx.without(removed)
    for t in removed:
        assert t not in tb80.labels                                  # nimic din holdout in TBox-80
    for t, ps in gold.items():
        assert all(p in tb80.labels for p in ps)                     # parintii adevarati raman
    # determinism
    assert holdout_stub(tx, 0.3, 1, 2) == (removed, gold)


@test
def test_c_value_and_selection():
    df = {"reinforcement learning": 30, "reinforcement": 30, "deep reinforcement learning": 20,
          "learning": 100, "graph neural network": 25}
    cv = C.c_value(df)
    assert cv["reinforcement"] < cv["reinforcement learning"]
    rows = C.select_candidates(df, {"learning": "learning"}, min_doc_freq=15, max_candidates=10)
    labels = [r["label"] for r in rows]
    assert "learning" not in labels                                   # exista deja in TBox
    assert "graph neural network" in labels
    assert all(r["candidate_id"].startswith("cand_") for r in rows)


@test
def test_cosine_topk():
    rng = np.random.default_rng(0)
    keys = rng.normal(size=(50, 8)).astype(np.float32)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    idx, sc = cosine_topk(keys[:5], keys, 3)
    assert (idx[:, 0] == np.arange(5)).all()                          # fiecare vector e cel mai aproape de el insusi
    assert (np.diff(sc, axis=1) <= 1e-6).all()                        # scoruri descrescatoare


@test
def test_lexical_head_bonus():
    ci = ClassIndex(["rl", "ml", "dl"], ["reinforcement learning", "machine learning", "deep learning"])
    top = LexicalAnchorer(ci).topk("deep reinforcement learning", 3)
    assert top[0][0] == "rl"


@test
def test_tau_and_provenance():
    from tbox_ext.anchoring import apply_tau
    opts = [("a", 0.9), ("b", 0.6), ("c", 0.3)]
    assert apply_tau(opts, None) == opts
    assert apply_tau(opts, 0.5) == [("a", 0.9), ("b", 0.6)]
    assert apply_tau(opts, 0.95) == []
    kw = dict(run_id="r", eval_set="novel", candidate_id="c", label="l", method="B1",
              iteration=0, rank=1, parent_id="p", score=0.5)
    r = I.anchoring_row(**kw, contexts=["s1", "s2"], context_sources=["2101.00001", "2101.00002"])
    assert r["context_sources"] == ["2101.00001", "2101.00002"]
    try:
        I.anchoring_row(**kw, contexts=["s1", "s2"], context_sources=["doar-unul"])
        raise AssertionError("trebuia respins: surse nealiniate")
    except ValueError:
        pass


@test
def test_llm_output_is_validated():
    assert R.parse_choice({"choice": "O2"}, 3)[0] == 1
    assert R.parse_choice({"choice": "none"}, 3)[0] is None
    for bad in ({"choice": "O9"}, {"choice": "machine_learning"}, {}):
        try:
            R.parse_choice(bad, 3)
            raise AssertionError("trebuia respins")
        except ValueError:
            pass
    assert R._safe_json('```json\n{"choice": "O1"}\n```') == {"choice": "O1"}

    class Broken:
        model_name, usage = "x", None

        def complete_json(self, s, u):
            return {"choice": "__import__('os')"}
    res = R.rerank(Broken(), "x", [], [("a", .9), ("b", .8)], [("A", "A"), ("B", "B")])
    assert not res.valid_llm_output and res.ordered[0][0] == "a"      # fallback controlat


@test
def test_interface_rows():
    r = I.anchoring_row(run_id="r", eval_set="discovered", candidate_id="c", label="l", contexts=[],
                        method="B1", iteration=0, rank=1, parent_id="p", score=0.5)
    assert set(r) == set(I.ANCHORING_COLUMNS)
    for bad in (dict(method="B9"), dict(iteration=1, method="B2"), dict(rank=0)):
        kw = dict(run_id="r", eval_set="discovered", candidate_id="c", label="l", contexts=[],
                  method="B1", iteration=0, rank=1, parent_id="p", score=0.5)
        kw.update(bad)
        try:
            I.anchoring_row(**kw)
            raise AssertionError("trebuia respins")
        except ValueError:
            pass
    v = I.validation_row(run_id="r", eval_set="discovered", candidate_id="c", method="B4", iteration=0,
                         parent_id="p", verdict="accepted")
    assert set(v) == set(I.VALIDATION_COLUMNS)
    assert "CREATE TABLE IF NOT EXISTS" in I.ddl("t", I.ANCHORING_COLUMNS)


@test
def test_end_to_end_local():
    tx, abstracts = load_sample()
    removed, gold = holdout_stub(tx, 0.3, 3, 2)
    tb80 = tx.without(removed)
    emb, llm = HashingEmbedder(dim=128), R.FakeLLM()
    classes = build_class_index(tb80, emb)

    disc = discovered_candidates(abstracts, tb80, min_doc_freq=3, max_candidates=200)
    found = {normalize_term(l) for l in disc.labels}
    assert "retrieval-augmented generation" in found                  # concept nou descoperit
    assert "deep learning" not in found                               # exista in TBox-80

    oracle = holdout_oracle_candidates(abstracts, tx, gold)
    assert oracle.ids and set(oracle.gold_parents) == set(oracle.ids)

    rows = anchor_all(oracle, tb80, classes, emb, llm, run_id="test") + \
        anchor_all(disc, tb80, classes, emb, llm, run_id="test")
    for r in rows:
        I.check_anchoring_row(r)
        assert r["parent_id"] is None or r["parent_id"] in tb80.labels  # niciodata un parinte din holdout
    validator = SymbolicValidator(tb80, {}, ValidatorConfig(branch_max_depth=2, branch_min_size=2))
    rows, vals = closed_loop(rows, lambda rs: validator.validate(rs), tb80, llm, "test", max_iterations=2)
    assert all(r["iteration"] <= 2 for r in rows)
    # un parinte respins nu mai e propus din nou pentru acelasi candidat
    rejected = {(v["candidate_id"], v["parent_id"]) for v in vals if v["verdict"] == "rejected"}
    later = {(r["candidate_id"], r["parent_id"]) for r in rows
             if r["method"] == "B4" and r["iteration"] > 0 and r["rank"] == 1}
    assert not (rejected & later)

    # tau foarte mare: niciun candidat nu trece pragul -> B2 fara parinte, trimis la expert, fara apel LLM
    calls_before = llm.usage.requests
    strict = anchor_all(oracle, tb80, classes, emb, llm, run_id="tau", tau=1.01)
    b2 = [r for r in strict if r["method"] == "B2"]
    assert b2 and all(r["parent_id"] is None and r["llm_justification"].startswith("below_tau") for r in b2)
    assert llm.usage.requests == calls_before

    # metrica de depanare (NU rezultat): Hits@1 pe holdout_oracle, cu embedder fals
    hits = {}
    for m in ("B0", "B1", "B2"):
        top1 = {r["candidate_id"]: r["parent_id"] for r in rows
                if r["method"] == m and r["rank"] == 1 and r["eval_set"] == "holdout_oracle"}
        hits[m] = sum(top1.get(c) in ps for c, ps in oracle.gold_parents.items()) / len(oracle.gold_parents)
    print("   [debug, date sintetice] oracle n=%d, Hits@1: %s" % (len(oracle.ids), hits))
    print("   [debug] randuri anchoring=%d, validari=%d, respinse=%d, iteratii B4>0=%d" % (
        len(rows), len(vals), len(rejected), len(later)))


if __name__ == "__main__":
    print("OK:", len(PASSED), "teste:", ", ".join(PASSED))
