# Databricks notebook source
# MAGIC %md
# MAGIC # 12 · Evaluare (Membrul B)
# MAGIC Hits@1/5, MRR, Wu-Palmer, acoperire/precizie, consistență, duplicate, cost uman, McNemar, analiza erorilor.
# MAGIC **Toate cifrele din paper vin din acest notebook, rulat pe `run_id`-ul final.** Ieșiri: `gold.evaluation_metrics`,
# MAGIC `gold.evaluation_cases`, `gold.manual_eval_sheet`.

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ../member_a/_common

# COMMAND ----------

from pyspark.sql import functions as F
from tbox_ext import evaluation as E
from tbox_ext.validator import validator_from_config, audit_on_gold

full, tbox80, gold, holdout_src = load_tbox()
assert not holdout_src.endswith("holdout_stub"), "evaluarea oficială cere gold.holdout"
MB = CFG["member_b"]
anch = [r.asDict() for r in spark.table(T_ANCHOR).filter(F.col("run_id") == RUN_ID).collect()]
vals = [r.asDict() for r in spark.table(T_VALID).filter(F.col("run_id") == RUN_ID).collect()]

src_ids = sorted({s for r in anch for s in (r["context_sources"] or [])})
paper_primary = {}
if src_ids:
    paper_primary = {r.id: r.primary_category for r in spark.table(f"{SILVER}.papers")
                     .join(spark.createDataFrame([(i,) for i in src_ids], "id string"), "id")
                     .select("id", "primary_category").collect()}
validator = validator_from_config(tbox80, paper_primary, MB)
tau = MB["evaluation"]["tau"]

# COMMAND ----------

# MAGIC %md ## Calitate pe `holdout_oracle`

# COMMAND ----------

out = E.build_outcomes(anch, vals, "holdout_oracle", tau)
metrics = E.evaluate_methods(out, gold, full, validator.consistent)
import pandas as pd
display(pd.DataFrame(metrics).T)

comparisons = {f"{a}_vs_{b}": E.mcnemar(out, gold, a, b) for a, b in (("B1", "B2"), ("B2", "B3"), ("B3", "B4"), ("B2", "B4"))}
print(comparisons)

# solidetatea regulilor: cât de des respinge validatorul părintele CORECT? (calibrează pragurile)
audit = audit_on_gold(validator, [r for r in anch if r["eval_set"] == "holdout_oracle"], gold)
print("audit gold:", audit)

# COMMAND ----------

# MAGIC %md ## Setul `novel`: duplicate și cost uman (nu există gold)

# COMMAND ----------

novel_b2 = E.duplicate_rate(vals, "B2", 0, "novel")
cases = E.error_cases(out, gold, tbox80.labels | full.labels)
print("novel duplicate:", novel_b2)
print("verdicte B2:", E.verdict_breakdown(vals, "B2", 0), "| B4:", E.verdict_breakdown(vals, "B4"))

# COMMAND ----------

# scriere (format lung: usor de pus în tabele de paper)
rows = []
for m, d in metrics.items():
    for k, v in d.items():
        if isinstance(v, (int, float)):
            rows.append((RUN_ID, "holdout_oracle", m, k, float(v)))
for k, d in comparisons.items():
    for kk, v in d.items():
        rows.append((RUN_ID, "holdout_oracle", k, f"mcnemar_{kk}", float(v)))
rows.append((RUN_ID, "novel", "B2", "duplicate_rate", float(novel_b2["duplicate_rate"])))
rows.append((RUN_ID, "holdout_oracle", "validator", "false_reject_rate_on_gold", float(audit["false_reject_rate"])))
schema = "run_id string, eval_set string, method string, metric string, value double"
spark.sql(f"CREATE TABLE IF NOT EXISTS {GOLD}.evaluation_metrics ({schema}) USING DELTA")
spark.sql(f"DELETE FROM {GOLD}.evaluation_metrics WHERE run_id = '{RUN_ID}'")
spark.createDataFrame(rows, schema).write.format("delta").mode("append").saveAsTable(f"{GOLD}.evaluation_metrics")

case_rows = [(RUN_ID, kind, json.dumps(c, ensure_ascii=False)) for kind, cs in cases.items() for c in cs]
cschema = "run_id string, kind string, payload string"
spark.sql(f"CREATE TABLE IF NOT EXISTS {GOLD}.evaluation_cases ({cschema}) USING DELTA")
spark.sql(f"DELETE FROM {GOLD}.evaluation_cases WHERE run_id = '{RUN_ID}'")
if case_rows:
    spark.createDataFrame(case_rows, cschema).write.format("delta").mode("append").saveAsTable(f"{GOLD}.evaluation_cases")

# evaluarea manuală (S7): aceleași 50 de noțiuni `novel` pentru amândoi; fiecare completează SEPARAT
sheet = E.manual_eval_items(anch, MB["evaluation"]["manual_eval_n"], MB["evaluation"]["manual_eval_seed"])
if sheet:
    spark.createDataFrame(sheet).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(f"{GOLD}.manual_eval_sheet")
log_mlflow({"tau": tau}, {f"{m}_{k}": v for m, d in metrics.items() for k, v in d.items() if isinstance(v, (int, float))}, "12_evaluate")
dbutils.notebook.exit(json.dumps({"n_metrics": len(rows), "n_cases": len(case_rows)}))
