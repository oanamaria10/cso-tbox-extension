# Partea Membrului B (de completat de colegul tau)

Membrul A a lasat aici doar ce e necesar ca pipeline-ul sa ruleze cap-coada.

| Notebook | Stare | Ce trebuie sa faca |
|---|---|---|
| `10_holdout_and_owl.py` | scris (neexecutat in Databricks) | CSO (`silver.cso_topics`, `silver.cso_edges`) → OWL; holdout oficial 20% → `gold.holdout`; disjunctii extrase din date |
| `11_validate.py` | scris, testat local; STUB ramane ca rezerva. Real: `src/tbox_ext/validator.py` |
| `11_validate_STUB.py` | surogat de la A | De inlocuit cu validatorul real: reasoner (HermiT prin owlready2) + reguli (cicluri, duplicate, parinte cel mai specific) |
| `12_evaluate.py` | scris (neexecutat in Databricks); logica in `src/tbox_ext/evaluation.py` | Hits@1/@5, MRR, Wu-Palmer, rata de consistenta, duplicate, cost; comparatie B0–B4 |

## Ce primesti de la A

`silver.anchoring_candidates` — vezi `contracts/anchoring_candidates.sql`.
Pentru B3 validezi randurile `method = 'B2'`; pentru bucla B4 validezi `method = 'B4'` la fiecare `iteration`.

## Ce ii dai lui A

`gold.validation_results` — vezi `contracts/validation_results.sql`. Pentru o respingere, completeaza
`explanation` (motivul, in engleza, scurt: il citeste LLM-ul) si `forbidden_parents`.

`gold.holdout` — schema: `topic_id STRING, label STRING, depth INT, gold_parents ARRAY<STRING>, holdout_version STRING`.
Cand exista, notebook-urile lui A il folosesc automat in locul `silver.holdout_stub`.

## Contract cu ADF

Notebook-ul de validare primeste `run_id` si `iteration` si se termina cu
`dbutils.notebook.exit(json.dumps({"n_validated": ..., "n_rejected_b4": ...}))`.
