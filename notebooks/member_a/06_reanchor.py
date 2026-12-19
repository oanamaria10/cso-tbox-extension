# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Re-ancorare (bucla inchisa B4), o iteratie
# MAGIC Pornit de ADF in activitatea `Until`, cu parametrul `iteration` = 1, 2, ...
# MAGIC 1. citeste din `gold.validation_results` respingerile B4 de la iteratia anterioara (scrise de Membrul B)
# MAGIC 2. scoate parintii interzisi din optiunile top-k (B1) si ii da LLM-ului motivele respingerii
# MAGIC 3. scrie noile propuneri in `silver.anchoring_candidates` cu `iteration` curent
# MAGIC 4. intoarce catre ADF numarul de propuneri noi (0 → bucla se opreste)

# COMMAND ----------

# MAGIC %pip install -q -r ../../requirements.txt

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

dbutils.widgets.text("iteration", "1", "iteration")
ITER = int(dbutils.widgets.get("iteration"))
E, AN = CFG["embeddings"], CFG["anchoring"]
if ITER < 1:
    raise ValueError("iteration trebuie sa fie >= 1")
if ITER > AN["max_reanchor_iterations"]:   # ADF a cerut mai multe iteratii decat permite config-ul
    dbutils.notebook.exit(json.dumps({"new_proposals": 0, "iteration": ITER, "skipped": "max_iterations"}))

import pandas as pd
from pyspark.sql import functions as F
from tbox_ext.interface import ANCHORING_COLUMNS
from tbox_ext.reanchor import build_histories, needs_reanchoring

full, tbox80, gold, holdout_src = load_tbox()
vals = [r.asDict() for r in spark.table(T_VALID)
        .filter((F.col("run_id") == RUN_ID) & (F.col("method") == "B4") & (F.col("iteration") < ITER)).collect()]
hist = build_histories(vals, lambda p: tbox80.labels.get(p, p))
todo_ids = [c for c, h in hist.items() if needs_reanchoring(h, ITER)]
print(f"iteratia {ITER}: {len(todo_ids)} candidati respinsi la iteratia {ITER - 1}")

if not todo_ids:
    dbutils.notebook.exit(json.dumps({"new_proposals": 0, "iteration": ITER}))

# COMMAND ----------

b1 = (spark.table(T_ANCHOR)
      .filter((F.col("run_id") == RUN_ID) & (F.col("method") == "B1") & F.col("candidate_id").isin(todo_ids))
      .groupBy("candidate_id", "eval_set", "label")
      .agg(F.first("contexts").alias("contexts"), F.first("context_sources").alias("context_sources"),
           F.sort_array(F.collect_list(F.struct("rank", "parent_id", "score"))).alias("opts")))
hist_df = spark.createDataFrame([(c, sorted(hist[c].forbidden), hist[c].feedback[-3:]) for c in todo_ids],
                                "candidate_id STRING, forbidden ARRAY<STRING>, feedback ARRAY<STRING>")
tasks = b1.join(hist_df, "candidate_id")
opt_text = {i: (tbox80.labels[i], " > ".join(tbox80.path_to_root(i))) for i in tbox80.topics}  # in closure

LP = llm_params()                       # secretele se citesc pe driver
run_id, it, tau = RUN_ID, ITER, AN.get("tau")
deployment = llm_name()
OUT_SCHEMA = ", ".join(f"{c} {t.replace(' NOT NULL', '')}" for c, t in ANCHORING_COLUMNS.items()) + \
             ", prompt_tokens LONG, completion_tokens LONG, llm_valid BOOLEAN"


def reanchor_partition(itr):
    from tbox_ext.interface import anchoring_row
    from tbox_ext.reanchor import History, reanchor_one
    from tbox_ext.anchoring import apply_tau
    from tbox_ext.providers import build_llm
    llm = build_llm(LP)
    opt = opt_text
    for pdf in itr:
        rows = []
        for r in pdf.itertuples(index=False):
            h = History(r.candidate_id, set(r.forbidden), list(r.feedback), it - 1, "rejected")
            options = apply_tau([(o["parent_id"], o["score"]) for o in r.opts], tau)
            srcs = list(r.context_sources) if r.context_sources is not None else []
            p0, c0 = llm.usage.prompt_tokens, llm.usage.completion_tokens
            rr = reanchor_one(llm, r.label, list(r.contexts), options, lambda p: opt[p], h)
            dp, dc = llm.usage.prompt_tokens - p0, llm.usage.completion_tokens - c0
            for rank, (p, s) in enumerate(rr.ordered, 1):
                rows.append({**anchoring_row(run_id=run_id, eval_set=r.eval_set, candidate_id=r.candidate_id,
                                             label=r.label, contexts=list(r.contexts),
                                             context_sources=srcs, method="B4",
                                             iteration=it, rank=rank, parent_id=p, score=s,
                                             llm_justification=rr.justification if rank == 1 else None),
                             "prompt_tokens": dp if rank == 1 else 0, "completion_tokens": dc if rank == 1 else 0,
                             "llm_valid": rr.valid_llm_output})
        if rows:
            yield pd.DataFrame(rows)


T_STAGE = f"{SILVER}.anchoring_staging"
spark.sql(f"DELETE FROM {T_STAGE} WHERE run_id = '{RUN_ID}' AND iteration = {ITER}")
(tasks.repartition(AN["rerank_parallel_requests"])
 .mapInPandas(reanchor_partition, OUT_SCHEMA)
 .write.format("delta").mode("append").saveAsTable(T_STAGE))

stage = spark.table(T_STAGE).filter((F.col("run_id") == RUN_ID) & (F.col("iteration") == ITER))
spark.sql(f"DELETE FROM {T_ANCHOR} WHERE run_id = '{RUN_ID}' AND iteration = {ITER}")
stage.select(*ANCHORING_COLUMNS).write.format("delta").mode("append").saveAsTable(T_ANCHOR)

n_new = stage.filter((F.col("rank") == 1) & F.col("parent_id").isNotNull()).count()
u = stage.agg(F.sum("prompt_tokens").alias("p"), F.sum("completion_tokens").alias("c")).first()
log_mlflow({"stage": f"06_reanchor_it{ITER}", "model": deployment},
           {"n_reanchored": len(todo_ids), "n_new_proposals": n_new,
            "prompt_tokens": float(u.p or 0), "completion_tokens": float(u.c or 0)}, f"06_reanchor_it{ITER}")
dbutils.notebook.exit(json.dumps({"new_proposals": n_new, "iteration": ITER}))
