# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup: schemele Unity Catalog si tabelele-interfata
# MAGIC Se ruleaza o singura data. Creeaza `bronze`, `silver`, `gold` si cele doua tabele comune A ↔ B,
# MAGIC ca Membrul B sa poata lucra pe ele din prima zi.
# MAGIC
# MAGIC Daca nu aveti drept de `CREATE CATALOG`, creati catalogul din Catalog Explorer
# MAGIC (cu locatia gestionata pe contul ADLS) si rulati doar restul.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from tbox_ext.interface import ANCHORING_COLUMNS, VALIDATION_COLUMNS, ddl

try:
    spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
except Exception as e:   # ex. Databricks Free Edition: folositi catalogul existent 'workspace'
    print(f"Nu pot crea catalogul {CATALOG} ({type(e).__name__}); il folosesc daca exista deja.")
for s in CFG["schemas"].values():
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{s}")

spark.sql(ddl(T_ANCHOR, ANCHORING_COLUMNS, partitioned_by=("run_id",)))
spark.sql(ddl(T_VALID, VALIDATION_COLUMNS, partitioned_by=("run_id",)))

# gold.holdout il creeaza Membrul B. Schema convenita (si a stub-ului silver.holdout_stub):
#   topic_id STRING, label STRING, depth INT, gold_parents ARRAY<STRING>, holdout_version STRING

for t in (T_ANCHOR, T_VALID):
    print(t)
    display(spark.sql(f"DESCRIBE TABLE {t}"))
