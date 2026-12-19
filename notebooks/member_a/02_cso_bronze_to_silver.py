# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · CSO: bronze → silver (+ holdout surrogat)
# MAGIC **Intrare:** dump-ul CSV de triple CSO copiat de ADF in `bronze/cso/`.
# MAGIC **Iesire:** `silver.cso_topics`, `silver.cso_edges` si, DOAR daca Membrul B nu a livrat inca
# MAGIC `gold.holdout`, un `silver.holdout_stub` cu aceeasi schema.
# MAGIC
# MAGIC Ontologia are ~14k noduri: dupa citirea distribuita a triplelor, ierarhia incape pe driver
# MAGIC (calculul adancimii e un BFS, nu are sens distribuit).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from pyspark.sql import functions as F
from tbox_ext.cso import Taxonomy, holdout_stub

dbutils.widgets.text("snapshot", "", "snapshot (yyyy-MM-dd, gol = cel mai recent)")
src = snapshot_path(CFG["storage"]["cso_bronze_path"], dbutils.widgets.get("snapshot"))
print("citesc:", src)
triples = (spark.read.option("header", "false").option("quote", '"').option("escape", '"')
           .csv(src).toDF("s", "p", "o"))

strip = lambda c: F.regexp_replace(F.col(c), r"^<|>$", "")
local = lambda c: F.regexp_extract(strip(c), r"([^/#]+)$", 1)
t = (triples.withColumn("s_uri", strip("s")).withColumn("o_uri", strip("o"))
     .withColumn("p_local", local("p")))

used = CFG["cso"]["relations_used"]
edges = (t.filter(F.col("p_local").isin(used))
         .filter(F.col("s_uri").contains("/topics/") & F.col("o_uri").contains("/topics/"))
         .select(F.expr("url_decode(regexp_extract(s_uri, '([^/]+)$', 1))").alias("src"),
                 F.col("p_local").alias("rel"),
                 F.expr("url_decode(regexp_extract(o_uri, '([^/]+)$', 1))").alias("dst"))
         .filter("src != dst").dropDuplicates())

labels = (t.filter(F.col("p_local") == "label").filter(F.col("s_uri").contains("/topics/"))
          .select(F.expr("url_decode(regexp_extract(s_uri, '([^/]+)$', 1))").alias("topic_id"),
                  # rand real din dump: "zoogeography"@en .  -> zoogeography (fara ghilimele, tag de limba, ' .')
                  F.trim(F.regexp_extract(F.col("o"), r'^"?(.*?)"?(@[A-Za-z][A-Za-z-]*)?(\^\^\S+)?\s*\.?\s*$', 1))
                  .alias("label"))
          .dropDuplicates(["topic_id"]))

edges.write.format("delta").mode("overwrite").saveAsTable(f"{SILVER}.cso_edges")

# COMMAND ----------

# Ierarhia pe driver: adancime, nr. copii, eticheta (din rdfs:label sau din ID)
e_rows = [(r.src, r.rel, r.dst) for r in spark.table(f"{SILVER}.cso_edges").collect()]
lab = {r.topic_id: r.label for r in labels.collect()}
ids = {a for a, _, b in e_rows} | {b for _, _, b in e_rows}
tx = Taxonomy.from_edges([(i, lab.get(i, i.replace("_", " "))) for i in ids], e_rows)
depth = tx.depths()
topics = [(i, tx.labels[i], depth[i], len(tx.children.get(i, ())), len(tx.parents.get(i, ()))) for i in tx.topics]
spark.createDataFrame(topics, "topic_id STRING, label STRING, depth INT, n_children INT, n_parents INT") \
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{SILVER}.cso_topics")

print("topics:", len(topics), " edges:", len(e_rows), " roots:", tx.roots()[:10])
display(spark.table(f"{SILVER}.cso_topics").groupBy("depth").count().orderBy("depth"))

# COMMAND ----------

# Holdout surrogat (doar pana livreaza B gold.holdout)
if not table_exists(f"{GOLD}.holdout"):
    H = CFG["holdout_stub"]
    removed, gold = holdout_stub(tx, H["fraction"], H["seed"], H["min_depth"])
    rows = [(t_, tx.labels[t_], depth[t_], gold.get(t_, []), f"stub-seed{H['seed']}") for t_ in sorted(removed)]
    spark.createDataFrame(rows, "topic_id STRING, label STRING, depth INT, gold_parents ARRAY<STRING>, holdout_version STRING") \
         .write.format("delta").mode("overwrite").saveAsTable(f"{SILVER}.holdout_stub")
    print(f"holdout_stub: {len(removed)} noduri scoase, {len(gold)} cu parinti in TBox-80")
else:
    print("gold.holdout exista (Membrul B) -> nu se creeaza stub")

log_mlflow({"stage": "02_cso"}, {"n_topics": len(topics), "n_edges": len(e_rows)}, "02_cso")
dbutils.notebook.exit(json.dumps({"n_topics": len(topics)}))
