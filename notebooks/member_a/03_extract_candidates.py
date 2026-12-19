# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Extragerea conceptelor candidate (distribuit)
# MAGIC 1. n-grame normalizate per abstract → frecventa pe documente (**Spark: explode + groupBy**)
# MAGIC 2. scor C-value + eliminarea a ce exista deja in TBox-80 (pe driver, pe termenii frecventi)
# MAGIC 3. propozitii-context pentru fiecare candidat (**Spark: mapInPandas + broadcast**)
# MAGIC 4. filtru LLM optional pe top-N
# MAGIC
# MAGIC **Iesire:** `silver.candidates` cu doua seturi:
# MAGIC - `holdout_oracle`: conceptele ascunse (eticheta lor) cu contexte din corpus → masoara ancorarea
# MAGIC - `novel`: candidati care nu exista nici in CSO-ul complet → evaluare manuala (concepte cu adevarat noi)
# MAGIC
# MAGIC Etichetele din holdout se folosesc DOAR ca sa alegem ce evaluam, niciodata ca intrare pentru predictie.

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import pandas as pd
from pyspark.sql import functions as F, types as T, Window
from tbox_ext.text import doc_ngrams, find_term_sentences, normalize_term
from tbox_ext.candidates import select_candidates, candidate_id, discovery_coverage

K = CFG["candidates"]
full, tbox80, gold, holdout_src = load_tbox()
print("holdout din:", holdout_src, "| TBox-80:", len(tbox80.labels), "clase")

papers = spark.table(f"{SILVER}.papers").select("id", "abstract_clean")


@F.pandas_udf(T.ArrayType(T.StringType()))
def ngrams_udf(s: pd.Series) -> pd.Series:
    return s.map(lambda t: sorted(doc_ngrams(t or "", K["ngram_min"], K["ngram_max"])))


doc_freq = (papers.select(F.explode(ngrams_udf("abstract_clean")).alias("term"))
            .groupBy("term").count()
            .filter(F.col("count") >= K["min_doc_freq"]))
doc_freq.write.format("delta").mode("overwrite").saveAsTable(f"{SILVER}.term_doc_freq")
n_terms = spark.table(f"{SILVER}.term_doc_freq").count()
print("termeni cu doc_freq >=", K["min_doc_freq"], ":", n_terms)

# COMMAND ----------

# Pasul 2 pe driver: dupa filtrul de frecventa raman de ordinul sutelor de mii de termeni (incap in memorie)
df_map = {r.term: r["count"] for r in spark.table(f"{SILVER}.term_doc_freq").collect()}
cands = select_candidates(df_map, tbox80.normalized_label_index(), K["min_doc_freq"], K["max_candidates"])
full_index = full.normalized_label_index()

holdout_norm = {normalize_term(full.labels[t]): t for t in gold}
cov = discovery_coverage([c["label"] for c in cands], {t: full.labels[t] for t in gold})
print("acoperire la descoperire (holdout regasit printre candidati):", round(cov["coverage"], 4))

novel = [c for c in cands if c["label"] not in full_index][: K["llm_filter_top_n"]]
oracle_terms = set(holdout_norm)
wanted = {c["label"] for c in novel} | oracle_terms

# COMMAND ----------

# Pasul 3 distribuit: contexte. Setul de termeni e capturat in closure si trimis cu functia la executori
# (fara sparkContext.broadcast, care nu e disponibil pe clusterele UC in mod Standard/serverless).
terms_set = frozenset(wanted)
k_ctx, max_chars = K["contexts_per_candidate"], K["max_context_chars"]


def ctx_partition(it):
    terms = terms_set
    for pdf in it:
        out = [(term, sent[:max_chars], pid)
               for pid, txt in zip(pdf["id"], pdf["abstract_clean"].fillna(""))
               for term, sent in find_term_sentences(txt, terms)]
        yield pd.DataFrame(out, columns=["term", "sentence", "paper_id"])


# Provenienta (Cursul 3): fiecare context pastreaza ID-ul arXiv din care provine
ctx = (papers.mapInPandas(ctx_partition, "term STRING, sentence STRING, paper_id STRING")
       .dropDuplicates(["term", "sentence"])
       .withColumn("rn", F.row_number().over(Window.partitionBy("term").orderBy(F.sha2("sentence", 256))))
       .filter(F.col("rn") <= k_ctx)
       .groupBy("term").agg(F.sort_array(F.collect_list(F.struct("rn", "sentence", "paper_id"))).alias("c")))
ctx_map = {r.term: ([x.sentence for x in r.c], [x.paper_id for x in r.c]) for r in ctx.collect()}

# COMMAND ----------

# Pasul 4 (optional): filtrul LLM pe candidatii "novel" -> pastreaza doar subiecte de informatica.
# Cu cota LLM mica (abonament de student), puneti "llm_filter_enabled": false.
from tbox_ext.providers import build_llm
from tbox_ext.rerank import filter_terms

if K.get("llm_filter_enabled", True):
    llm = build_llm(llm_params())
    keep = filter_terms(llm, [c["label"] for c in novel], K["llm_filter_batch"])
    llm_usage = llm.usage.as_dict()
    print("filtru LLM:", sum(keep.values()), "pastrati din", len(keep), "| tokeni:", llm_usage)
else:
    keep, llm_usage = {}, {}
    print("filtru LLM dezactivat: toti candidatii novel sunt pastrati")

# COMMAND ----------

rows = []
for c in novel:
    sents, srcs = ctx_map.get(c["label"], ([], []))
    rows.append(("novel", c["candidate_id"], c["label"], c["doc_freq"], c["c_value"],
                 sents, srcs, bool(keep.get(c["label"], True))))
for n, t in holdout_norm.items():
    if n in ctx_map:  # fara context in corpus nu putem ancora
        sents, srcs = ctx_map[n]
        rows.append(("holdout_oracle", candidate_id(n), n, int(df_map.get(n, 0)), None, sents, srcs, True))

schema = ("eval_set STRING, candidate_id STRING, label STRING, doc_freq INT, c_value DOUBLE, "
          "contexts ARRAY<STRING>, context_sources ARRAY<STRING>, llm_keep BOOLEAN")
(spark.createDataFrame(rows, schema).withColumn("run_id", F.lit(RUN_ID))
 .write.format("delta").mode("overwrite").option("replaceWhere", f"run_id = '{RUN_ID}'")
 .option("mergeSchema", "true").partitionBy("run_id").saveAsTable(f"{SILVER}.candidates"))

display(spark.table(f"{SILVER}.candidates").filter(F.col("run_id") == RUN_ID).groupBy("eval_set", "llm_keep").count())
metrics = {"n_terms": n_terms, "n_candidates": len(cands), "n_novel": len(novel),
           "n_oracle": sum(1 for r in rows if r[0] == "holdout_oracle"),
           "discovery_coverage": cov["coverage"], **{f"llm_{k}": v for k, v in llm_usage.items()}}
log_mlflow({"stage": "03_candidates", **K}, metrics, "03_candidates")
dbutils.notebook.exit(json.dumps({k: metrics[k] for k in ("n_candidates", "n_oracle")}))
