# Databricks notebook source

# COMMAND ----------

# MAGIC %pip install -q z3-solver owlready2

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ../member_a/_common

# COMMAND ----------

dbutils.widgets.text("iteration", "0", "iteration")
ITER = int(dbutils.widgets.get("iteration"))

from pyspark.sql import functions as F
from tbox_ext.interface import VALIDATION_COLUMNS
from tbox_ext.validator import validator_from_config

full, tbox80, gold, holdout_src = load_tbox()
if holdout_src.endswith("holdout_stub"):
    print("ATENȚIE: se folosește silver.holdout_stub, nu gold.holdout oficial")

methods = ["B2", "B4"] if ITER == 0 else ["B4"]
rows = [r.asDict() for r in spark.table(T_ANCHOR)
        .filter((F.col("run_id") == RUN_ID) & (F.col("iteration") == ITER) & (F.col("rank") == 1)
                & F.col("method").isin(methods)).collect()]
cand_ids = list({r["candidate_id"] for r in rows})


b1 = [r.asDict() for r in spark.table(T_ANCHOR)
      .filter((F.col("run_id") == RUN_ID) & (F.col("method") == "B1") & (F.col("iteration") == 0)
              & F.col("candidate_id").isin(cand_ids)).collect()] if cand_ids else []


src_ids = sorted({s for r in rows for s in (r["context_sources"] or [])})
paper_primary = {}
if src_ids:
    ids_df = spark.createDataFrame([(i,) for i in src_ids], "id string")
    paper_primary = {r.id: r.primary_category for r in
                     spark.table(f"{SILVER}.papers").join(ids_df, "id").select("id", "primary_category").collect()}

validator = validator_from_config(tbox80, paper_primary, CFG["member_b"])
out = validator.validate(rows, b1)

spark.sql(f"DELETE FROM {T_VALID} WHERE run_id = '{RUN_ID}' AND iteration = {ITER}")
if out:
    schema = ", ".join(f"{c} {t.replace(' NOT NULL', '')}" for c, t in VALIDATION_COLUMNS.items())
    spark.createDataFrame(out, schema).write.format("delta").mode("append").saveAsTable(T_VALID)

from collections import Counter
print("Z3 activ:", validator.z3_active, validator.z3_stats)
print("verdicte:", dict(Counter((v["method"], v["violated_axiom"] or v["verdict"]) for v in out)))
n_rej = sum(1 for v in out if v["verdict"] == "rejected" and v["method"] == "B4")
log_mlflow({"iteration": ITER, "rules": CFG["member_b"]["validator"]["rules"]},
           {"n_validated": len(out), "n_rejected_b4": n_rej}, f"11_validate_it{ITER}")
dbutils.notebook.exit(json.dumps({"n_validated": len(out), "n_rejected_b4": n_rej}))
