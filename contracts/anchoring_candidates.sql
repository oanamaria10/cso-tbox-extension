-- GENERAT din src/tbox_ext/interface.py. Nu editati manual: schimbati interface.py + DECISIONS.md.
-- Scrie: Membrul A | Citeste: Membrul B
CREATE TABLE IF NOT EXISTS tbox_ext.silver.anchoring_candidates (
  run_id STRING NOT NULL,
  eval_set STRING NOT NULL,
  candidate_id STRING NOT NULL,
  label STRING NOT NULL,
  contexts ARRAY<STRING>,
  context_sources ARRAY<STRING>,
  method STRING NOT NULL,
  iteration INT NOT NULL,
  rank INT NOT NULL,
  parent_id STRING,
  score DOUBLE,
  llm_justification STRING,
  created_at TIMESTAMP NOT NULL
) USING DELTA
PARTITIONED BY (run_id);
