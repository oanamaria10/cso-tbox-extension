# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Ancorare: B0 (lexical), B1 (embeddings), B2 (embeddings + LLM), B4 iteratia 0
# MAGIC **Iesire:** `silver.anchoring_candidates` (tabelul-interfata pe care il citeste Membrul B).
# MAGIC
# MAGIC - Matricea claselor (~11k × 512) e trimisa o data la fiecare executor (broadcast); vecinii se calculeaza
# MAGIC   pe partitii de candidati (`mapInPandas`).
# MAGIC - LLM-ul (B2) ruleaza pe tot setul `holdout_oracle` si pe un esantion din `novel` (cost controlat).
# MAGIC - B4 la iteratia 0 este identic cu B2; B3 nu se scrie separat: Membrul B il obtine validand randurile B2.
# MAGIC - Iesirea trece intai printr-un tabel de staging (cu costul pe rand), ca LLM-ul sa fie apelat o singura data.

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from tbox_ext.interface import ANCHORING_COLUMNS

E, AN = CFG["embeddings"], CFG["anchoring"]
full, tbox80, gold, holdout_src = load_tbox()

vec = spark.table(f"{SILVER}.entity_vectors").filter(F.col("run_id") == RUN_ID)
cls = vec.filter("entity_type = 'class'").select("entity_id", "vector").collect()
class_ids = [r.entity_id for r in cls]
class_mat = np.asarray([r.vector for r in cls], dtype=np.float32)
class_labels = [tbox80.labels[i] for i in class_ids]
class_nch = [len(tbox80.children.get(i, ())) for i in class_ids]
opt_text = {i: (tbox80.labels[i], " > ".join(tbox80.path_to_root(i))) for i in class_ids}

# capturat in closure (nu sparkContext.broadcast: indisponibil pe UC Standard/serverless); ~25 MB
CLASSES = {"ids": class_ids, "labels": class_labels, "mat": class_mat, "nch": class_nch, "opt": opt_text}

cands = (spark.table(f"{SILVER}.candidates").filter((F.col("run_id") == RUN_ID) & F.col("llm_keep"))
         .join(vec.filter("entity_type = 'candidate'").select(F.col("entity_id").alias("candidate_id"), "vector"),
               "candidate_id"))
# cine primeste LLM: holdout_oracle (tot, sau un esantion daca cota e mica) + un esantion din novel.
# Esantioanele sunt reproductibile (ordonate dupa sha256 al ID-ului).
novel_n = int(AN.get("novel_llm_sample") or 300)
oracle_n = AN.get("oracle_llm_sample")          # null = toti
from pyspark.sql import Window
w = F.row_number().over(Window.partitionBy("eval_set").orderBy(F.sha2("candidate_id", 256)))
oracle_ok = (F.col("eval_set") == "holdout_oracle") & (F.lit(oracle_n is None) | (F.col("_rn") <= F.lit(oracle_n or 0)))
cands = cands.withColumn("_rn", w).withColumn(
    "use_llm", oracle_ok | ((F.col("eval_set") == "novel") & (F.col("_rn") <= novel_n))).drop("_rn")
print(cands.groupBy("eval_set", "use_llm").count().collect())

# COMMAND ----------

LP = llm_params()                                # secretele se citesc pe driver
top_k, run_id, tau = AN["top_k"], RUN_ID, AN.get("tau")
deployment = llm_name()
print("LLM:", LP["provider"], deployment, "| tau:", tau)
OUT_SCHEMA = ", ".join(f"{c} {t.replace(' NOT NULL', '')}" for c, t in ANCHORING_COLUMNS.items()) + \
             ", prompt_tokens LONG, completion_tokens LONG, llm_valid BOOLEAN"


def anchor_partition(it):
    from tbox_ext.anchoring import BELOW_TAU, ClassIndex, LexicalAnchorer, apply_tau, embedding_topk
    from tbox_ext.embeddings import l2_normalize
    from tbox_ext.interface import anchoring_row
    from tbox_ext.providers import build_llm
    from tbox_ext.rerank import RerankResult, rerank
    b = CLASSES
    ci = ClassIndex(b["ids"], b["labels"], b["mat"], b["nch"])
    lex = LexicalAnchorer(ci)
    llm = build_llm(LP)
    for pdf in it:
        if pdf.empty:
            continue
        q = l2_normalize(np.asarray(pdf["vector"].tolist(), dtype=np.float32))
        emb = embedding_topk(q, ci, top_k)
        rows = []
        for i, r in enumerate(pdf.itertuples(index=False)):
            srcs = list(r.context_sources) if r.context_sources is not None else []
            common = dict(run_id=run_id, eval_set=r.eval_set, candidate_id=r.candidate_id,
                          label=r.label, contexts=list(r.contexts), context_sources=srcs, iteration=0)
            for rank, (p, s) in enumerate(lex.topk(r.label, top_k), 1):
                rows.append({**anchoring_row(**common, method="B0", rank=rank, parent_id=p, score=s),
                             "prompt_tokens": 0, "completion_tokens": 0, "llm_valid": None})
            for rank, (p, s) in enumerate(emb[i], 1):
                rows.append({**anchoring_row(**common, method="B1", rank=rank, parent_id=p, score=s),
                             "prompt_tokens": 0, "completion_tokens": 0, "llm_valid": None})
            if not r.use_llm:
                continue
            p0, c0 = llm.usage.prompt_tokens, llm.usage.completion_tokens
            opts = apply_tau(emb[i], tau)        # alpha_{k,tau} din Cursul 8
            if opts:
                rr = rerank(llm, r.label, list(r.contexts), opts, [b["opt"][p] for p, _ in opts])
            else:                                # niciun candidat peste prag -> la expert, fara apel LLM
                rr = RerankResult([(None, 0.0)], BELOW_TAU, None, True)
            dp, dc = llm.usage.prompt_tokens - p0, llm.usage.completion_tokens - c0
            for m in ("B2", "B4"):
                for rank, (p, s) in enumerate(rr.ordered, 1):
                    first = rank == 1 and m == "B2"
                    rows.append({**anchoring_row(**common, method=m, rank=rank, parent_id=p, score=s,
                                                 llm_justification=rr.justification if rank == 1 else None),
                                 "prompt_tokens": dp if first else 0, "completion_tokens": dc if first else 0,
                                 "llm_valid": rr.valid_llm_output})
        yield pd.DataFrame(rows)


T_STAGE = f"{SILVER}.anchoring_staging"
# rerulare a aceluiasi run_id = experiment de la zero: stergem TOATE iteratiile si verdictele vechi
if table_exists(T_STAGE):
    spark.sql(f"DELETE FROM {T_STAGE} WHERE run_id = '{RUN_ID}'")
spark.sql(f"DELETE FROM {T_ANCHOR} WHERE run_id = '{RUN_ID}'")
spark.sql(f"DELETE FROM {T_VALID} WHERE run_id = '{RUN_ID}'")
(cands.repartition(AN["rerank_parallel_requests"]).mapInPandas(anchor_partition, OUT_SCHEMA)
 .write.format("delta").mode("append").partitionBy("run_id").saveAsTable(T_STAGE))

# COMMAND ----------

stage = spark.table(T_STAGE).filter((F.col("run_id") == RUN_ID) & (F.col("iteration") == 0))
stage.select(*ANCHORING_COLUMNS).write.format("delta").mode("append").saveAsTable(T_ANCHOR)

summary = stage.groupBy("method", "eval_set").agg(F.countDistinct("candidate_id").alias("n_candidates"))
display(summary)
u = stage.agg(F.sum("prompt_tokens").alias("p"), F.sum("completion_tokens").alias("c"),
              F.avg(F.when(F.col("llm_valid").isNotNull() & (F.col("rank") == 1), F.col("llm_valid").cast("int")))
              .alias("valid_rate")).first()
print("tokeni LLM: prompt", u.p, "completion", u.c, "| raspunsuri LLM valide:", u.valid_rate)
# motivele fallback-urilor (filtru de continut, limitare, JSON invalid): de raportat la limitari
display(stage.filter((F.col("rank") == 1) & (F.col("llm_valid") == False) & (F.col("method") == "B2"))
        .groupBy(F.regexp_extract("llm_justification", r"invalid_llm_output: ([a-z_]+)", 1).alias("motiv")).count())
log_mlflow({"stage": "05_anchoring", "top_k": top_k, "tau": tau, "llm": deployment,
            "embeddings": CFG["embeddings"]["provider"], "holdout": holdout_src},
           {"prompt_tokens": float(u.p or 0), "completion_tokens": float(u.c or 0),
            "llm_valid_rate": float(u.valid_rate or 0)}, "05_anchoring")
dbutils.notebook.exit(json.dumps({"n_rows": stage.count()}))
