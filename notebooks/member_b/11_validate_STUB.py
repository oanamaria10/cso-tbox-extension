# Databricks notebook source
# MAGIC %md
# MAGIC # 11 · Validare — VERSIUNE SURROGAT (scrisa de Membrul A pentru teste)
# MAGIC **Membrul B inlocuieste acest notebook** cu validatorul real (OWL + reasoner + reguli).
# MAGIC Pastrati aceiasi parametri (`run_id`, `iteration`) si aceeasi iesire (`gold.validation_results`),
# MAGIC ca pipeline-ul ADF sa nu se schimbe.
# MAGIC
# MAGIC `iteration = 0` valideaza B2 si B4 (iteratia 0); `iteration >= 1` valideaza doar B4 la iteratia data.

# COMMAND ----------

# MAGIC %run ../member_a/_common

# COMMAND ----------

dbutils.widgets.text("iteration", "0", "iteration")
ITER = int(dbutils.widgets.get("iteration"))

from pyspark.sql import functions as F
from tbox_ext.interface import VALIDATION_COLUMNS
from tbox_ext.validator_stub import validate_stub

full, tbox80, gold, holdout_src = load_tbox()
methods = ["B2", "B4"] if ITER == 0 else ["B4"]
rows = [r.asDict() for r in spark.table(T_ANCHOR)
        .filter((F.col("run_id") == RUN_ID) & (F.col("iteration") == ITER) & (F.col("rank") == 1)
                & F.col("method").isin(methods)).collect()]
out = validate_stub(rows, tbox80)

spark.sql(f"DELETE FROM {T_VALID} WHERE run_id = '{RUN_ID}' AND iteration = {ITER}")
if out:
    schema = ", ".join(f"{c} {t.replace(' NOT NULL', '')}" for c, t in VALIDATION_COLUMNS.items())
    spark.createDataFrame(out, schema).write.format("delta").mode("append").saveAsTable(T_VALID)

n_rej = sum(1 for v in out if v["verdict"] == "rejected" and v["method"] == "B4")
print(f"validate STUB it={ITER}: {len(out)} verdicte, {n_rej} respinse (B4)")
dbutils.notebook.exit(json.dumps({"n_validated": len(out), "n_rejected_b4": n_rej}))
