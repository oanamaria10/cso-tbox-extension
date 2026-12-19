# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Holdout oficial + CSO în OWL (Membrul B)
# MAGIC **Intrare:** `silver.cso_topics`, `silver.cso_edges`. **Ieșire:** `gold.holdout` (20% frunze ascunse, reproductibil),
# MAGIC fișierul OWL al TBox-80 și un raport de consistență (reasoner).
# MAGIC După ce rulează acest notebook, Membrul A rulează din nou 03, 04 și 05: `load_tbox()` folosește automat `gold.holdout`.

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ../member_a/_common

# COMMAND ----------

from pyspark.sql import functions as F, types as T
from tbox_ext.cso import Taxonomy
from tbox_ext.holdout import make_holdout, verify_holdout
from tbox_ext.branches import build_branch_model
from tbox_ext.owl_export import build_ontology, save_owl, find_unsatisfiable, structural_report, java_available

MB = CFG["member_b"]
H = MB["holdout"]

# taxonomia COMPLETA direct din silver (nu prin load_tbox, ca sa nu depindem de un holdout vechi)
topics = [(r.topic_id, r.label) for r in spark.table(f"{SILVER}.cso_topics").select("topic_id", "label").collect()]
edges = [(r.src, r.rel, r.dst) for r in spark.table(f"{SILVER}.cso_edges").collect()]
full = Taxonomy.from_edges(topics, edges)
print("CSO complet:", len(full.labels), "noțiuni;", structural_report(full))

# COMMAND ----------

removed, rows = make_holdout(full, fraction=H["fraction"], seed=H["seed"], min_depth=H["min_depth"], version=H["version"])
problems = verify_holdout(full, removed, rows, H["fraction"], H["min_depth"])
assert not problems, problems[:10]                      # nu scriem un holdout cu scurgeri
print(f"holdout: {len(rows)} noțiuni (+ sinonime = {len(removed)} noduri scoase); versiune {H['version']}")

schema = T.StructType([T.StructField("topic_id", T.StringType(), False), T.StructField("label", T.StringType(), False),
                       T.StructField("depth", T.IntegerType(), False),
                       T.StructField("gold_parents", T.ArrayType(T.StringType()), False),
                       T.StructField("holdout_version", T.StringType(), False)])
(spark.createDataFrame([(r["topic_id"], r["label"], r["depth"], r["gold_parents"], r["holdout_version"]) for r in rows], schema)
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.holdout"))
display(spark.table(f"{GOLD}.holdout").groupBy("depth").count().orderBy("depth"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## OWL + reasoner pe TBox-80 (fără cele 20%)
# MAGIC Sinonimele sunt `altLabel` (D12), nu clase echivalente. Disjuncțiile se extrag DOAR din TBox-80.

# COMMAND ----------

tbox80 = full.without(removed)
V = MB["validator"]
model = build_branch_model(tbox80, V["branch_max_depth"], V["branch_min_size"], V["branch_max_overlap"])
print(f"{len(model.branches)} ramuri mari, {len(model.disjoint)} perechi disjuncte")

report = find_unsatisfiable(tbox80, model, {}, backend=MB["owl"]["reasoner"])
print("reasoner:", report["backend"], "| consistentă:", report["consistent"], "| clase nesatisfiabile:", report["unsatisfiable"][:10])
assert report["consistent"] and not report["unsatisfiable"]

onto, _ = build_ontology(tbox80, model.pairs())
try:
    save_owl(onto, MB["owl"]["output_path"])
    print("OWL salvat:", MB["owl"]["output_path"])
except Exception as e:
    print("Nu am putut salva OWL-ul (verifică calea / Volume-ul):", type(e).__name__, e)

# fiecare noțiune ascunsă are cel puțin un părinte rămas
miss = [r["topic_id"] for r in rows if not any(p in tbox80.labels for p in r["gold_parents"])]
assert not miss, miss[:10]
log_mlflow({"holdout_seed": H["seed"], "holdout_fraction": H["fraction"], "reasoner": report["backend"]},
           {"n_holdout": len(rows), "n_disjoint_pairs": len(model.disjoint), "n_branches": len(model.branches)}, "10_holdout_owl")
dbutils.notebook.exit(json.dumps({"n_holdout": len(rows), "reasoner": report["backend"]}))
