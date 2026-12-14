# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · arXiv: bronze → silver
# MAGIC **Intrare:** `arxiv-metadata-oai-snapshot.json` (JSON lines, ~3 mil. randuri) copiat de ADF in `bronze/arxiv/`.
# MAGIC **Iesire:** `silver.papers` (Delta, partitionat pe `year`), `silver.papers_quarantine` (randurile respinse, cu motiv)
# MAGIC si `silver.dq_papers` (controale de calitate).
# MAGIC
# MAGIC De ce Spark: fisierul are mai multi GB; filtrarea, parsarea datelor si deduplicarea se fac pe partitii, in paralel.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from pyspark.sql import functions as F, types as T

A = CFG["arxiv"]
dbutils.widgets.text("snapshot", "", "snapshot (yyyy-MM-dd, gol = cel mai recent)")
src = snapshot_path(CFG["storage"]["arxiv_bronze_path"], dbutils.widgets.get("snapshot"))
print("citesc:", src)

schema = T.StructType([
    T.StructField("id", T.StringType()),
    T.StructField("title", T.StringType()),
    T.StructField("abstract", T.StringType()),
    T.StructField("categories", T.StringType()),
    T.StructField("update_date", T.StringType()),
    T.StructField("versions", T.ArrayType(T.StructType([
        T.StructField("version", T.StringType()), T.StructField("created", T.StringType())]))),
])
raw = spark.read.schema(schema).json(src)          # schema explicita: fara inferenta pe GB de date
n_raw = raw.count()

# COMMAND ----------

import pandas as pd
from tbox_ext.text import clean_abstract


@F.pandas_udf(T.StringType())
def clean_udf(s: pd.Series) -> pd.Series:
    return s.map(clean_abstract)


cats = F.split(F.col("categories"), " ")
# anul primei versiuni ("Mon, 2 Apr 2007 19:18:42 GMT"); extras cu regex, robust la formate
year_v1 = F.regexp_extract(F.col("versions")[0]["created"], r"(\d{4})", 1)
year = F.coalesce(F.when(year_v1 != "", year_v1.cast("int")), F.year(F.to_date("update_date")))

# 1) selectia (ce e in scopul proiectului): categorii cs.* alese si intervalul de ani
in_scope = (raw
            .withColumn("cats", cats)
            .withColumn("primary_category", F.col("cats")[0])
            .withColumn("year", year)
            .filter(F.arrays_overlap("cats", F.array(*[F.lit(c) for c in A["categories"]])))
            .filter(F.col("year").between(A["year_from"], A["year_to"]))
            .withColumn("abstract_clean", clean_udf("abstract"))
            .dropDuplicates(["id"]))

# 2) contractul de date (Cursul 2): ce nu trece regulile merge in carantina, cu motivul, nu se pierde tacit
reason = (F.when(F.col("id").isNull(), "missing_id")
          .when(F.col("title").isNull(), "missing_title")
          .when(F.length("abstract_clean") < A["min_abstract_chars"], "abstract_too_short"))
checked = in_scope.withColumn("dq_reason", reason)   # fara .cache(): nu e suportat pe serverless
papers = checked.filter(F.col("dq_reason").isNull()) \
                .select("id", "title", "abstract_clean", "cats", "primary_category", "year")
(checked.filter(F.col("dq_reason").isNotNull())
 .select("id", "title", "year", "dq_reason", F.lit(RUN_ID).alias("run_id"))
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{SILVER}.papers_quarantine"))

(papers.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .partitionBy("year").saveAsTable(f"{SILVER}.papers"))

# COMMAND ----------

# Controale de calitate: salvate ca tabel, ca sa le puteti arata in prezentare
p = spark.table(f"{SILVER}.papers")
dq = {
    "run_id": RUN_ID,
    "n_raw": n_raw,
    "n_silver": p.count(),
    "n_quarantine": spark.table(f"{SILVER}.papers_quarantine").count(),
    "min_year": p.agg(F.min("year")).first()[0],
    "max_year": p.agg(F.max("year")).first()[0],
}
display(spark.table(f"{SILVER}.papers_quarantine").groupBy("dq_reason").count())
spark.createDataFrame([dq], "run_id STRING, n_raw LONG, n_silver LONG, n_quarantine LONG, min_year INT, max_year INT") \
     .write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(f"{SILVER}.dq_papers")
display(p.groupBy("year").count().orderBy("year"))
display(p.groupBy("primary_category").count().orderBy(F.desc("count")).limit(15))
log_mlflow({"stage": "01_arxiv", **A}, dq, "01_arxiv")
dbutils.notebook.exit(json.dumps({"n_silver": dq["n_silver"]}))
