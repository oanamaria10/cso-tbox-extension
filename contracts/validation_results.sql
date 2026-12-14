-- GENERAT din src/tbox_ext/interface.py. Nu editati manual: schimbati interface.py + DECISIONS.md.
-- Scrie: Membrul B | Citeste: Membrul A
CREATE TABLE IF NOT EXISTS tbox_ext.gold.validation_results (
  run_id STRING NOT NULL,
  eval_set STRING NOT NULL,
  candidate_id STRING NOT NULL,
  method STRING NOT NULL,
  iteration INT NOT NULL,
  parent_id STRING NOT NULL,
  verdict STRING NOT NULL,
  duplicate_of STRING,
  violated_axiom STRING,
  explanation STRING,
  forbidden_parents ARRAY<STRING>,
  validated_at TIMESTAMP NOT NULL
) USING DELTA
PARTITIONED BY (run_id);
