# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Embeddings pentru clase (TBox-80) si candidati
# MAGIC - Textul unei clase: eticheta + parinti + copii + sinonime, calculat **doar din TBox-80** (fara scurgeri din holdout).
# MAGIC - Textul unui candidat: eticheta + primele propozitii-context.
# MAGIC - **Cache** in `silver.embeddings` dupa `sha256(text) + model + dim`: o a doua rulare nu mai plateste aceiasi tokeni.
# MAGIC - Apelurile se fac in paralel din executori (`mapInPandas`); paralelismul = `parallel_requests`,
# MAGIC   ales sub cota TPM a deployment-ului (compromis viteza ↔ erori 429, de discutat in paper).

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import time
import pandas as pd
from pyspark.sql import functions as F
from tbox_ext.candidates import candidate_text
from tbox_ext.embeddings import text_hash

from tbox_ext.providers import embedder_model_name

E = CFG["embeddings"]
EP = embedder_params()                 # secretele (daca e cazul) se citesc aici, pe driver
# cheia de cache: furnizor/model (+ dimensiunea pentru API-urile care o permit)
MODEL_KEY = embedder_model_name(EP) + (f"@{E['dimensions']}" if EP["provider"] == "azure_openai" else "")
print("embeddings:", EP["provider"], MODEL_KEY)
full, tbox80, gold, holdout_src = load_tbox()

texts = [("class", t, tbox80.class_text(t)) for t in tbox80.topics]
cands = spark.table(f"{SILVER}.candidates").filter((F.col("run_id") == RUN_ID) & F.col("llm_keep")).collect()
texts += [("candidate", c.candidate_id, candidate_text(c.label, list(c.contexts))) for c in cands]

todo = spark.createDataFrame([(k, i, x, text_hash(x)) for k, i, x in texts],
                             "entity_type STRING, entity_id STRING, text STRING, text_hash STRING")
T_EMB = f"{SILVER}.embeddings"
if table_exists(T_EMB):
    have = spark.table(T_EMB).filter(F.col("model") == MODEL_KEY).select("text_hash").distinct()
    missing = todo.join(have, "text_hash", "left_anti")
else:
    missing = todo
missing = missing.dropDuplicates(["text_hash"])
n_missing = missing.count()
print(f"texte: {len(texts)}  de calculat: {n_missing}")

# COMMAND ----------

params, model_key = EP, MODEL_KEY    # capturate in closure (cheia, daca exista, nu se logheaza)


def embed_partition(it):
    from tbox_ext.providers import build_embedder
    emb = build_embedder(params)      # model open-source incarcat o data per partitie, sau client API
    for pdf in it:
        if pdf.empty:
            continue
        t0 = time.perf_counter()
        vecs = emb.embed(pdf["text"].tolist())
        n = len(pdf)
        # costul lotului se trece pe primul rand (ca suma pe coloana sa fie corecta)
        yield pd.DataFrame({"text_hash": pdf["text_hash"].values, "model": model_key, "dim": vecs.shape[1],
                            "vector": [v.astype(float).tolist() for v in vecs],
                            "prompt_tokens": [emb.usage.prompt_tokens] + [0] * (n - 1),
                            "seconds": [time.perf_counter() - t0] + [0.0] * (n - 1)})
        emb.usage.prompt_tokens = 0


if n_missing:
    # o singura actiune Spark peste mapInPandas -> fiecare text e trimis la API o singura data
    (missing.repartition(E["parallel_requests"])
     .mapInPandas(embed_partition, "text_hash STRING, model STRING, dim INT, vector ARRAY<DOUBLE>, "
                                   "prompt_tokens LONG, seconds DOUBLE")
     .withColumn("created_at", F.current_timestamp()).withColumn("created_by_run", F.lit(RUN_ID))
     .write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(T_EMB))
    usage = (spark.table(T_EMB).filter(F.col("created_by_run") == RUN_ID)
             .agg(F.sum("prompt_tokens").alias("tok"), F.sum("seconds").alias("sec")).first())
    print("tokeni embeddings:", usage.tok, " secunde-API (insumat):", round(usage.sec or 0, 1))
else:
    usage = None

# COMMAND ----------

# Tabel de legatura entitate -> vector, pentru notebook-ul 05
(todo.join(spark.table(T_EMB).filter(F.col("model") == MODEL_KEY).dropDuplicates(["text_hash"]), "text_hash")
 .select("entity_type", "entity_id", "text_hash", "vector").withColumn("run_id", F.lit(RUN_ID))
 .write.format("delta").mode("overwrite").option("replaceWhere", f"run_id = '{RUN_ID}'")
 .partitionBy("run_id").saveAsTable(f"{SILVER}.entity_vectors"))

n_vec = spark.table(f"{SILVER}.entity_vectors").filter(F.col("run_id") == RUN_ID).count()
assert n_vec == len({(k, i) for k, i, _ in texts}), "lipsesc vectori pentru unele entitati"
log_mlflow({"stage": "04_embeddings", "model_key": MODEL_KEY,
            **{k: v for k, v in E.items() if "secret" not in k and not k.startswith("_")}},
           {"n_texts": len(texts), "n_computed": n_missing,
            "prompt_tokens": float(usage.tok) if usage and usage.tok else 0.0}, "04_embeddings")
dbutils.notebook.exit(json.dumps({"n_vectors": n_vec}))
