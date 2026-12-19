# Databricks notebook source
# MAGIC %md
# MAGIC # _common — incarcat cu `%run ./_common` din fiecare notebook al Membrului A
# MAGIC Seteaza calea catre `src/`, citeste configurarea, defineste widget-urile comune si functii ajutatoare.
# MAGIC Secretele vin DOAR din secret scope-ul legat de Key Vault (niciodata din cod sau din config).

# COMMAND ----------

import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.getcwd(), "..", ".."))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import re as _re

# Ce fisier de configurare folosim: cel principal sau, pentru incercari in Free Edition, free_edition_test.json
dbutils.widgets.text("config", "project_config.json", "config")
_cfg_name = dbutils.widgets.get("config").strip()
if not _re.fullmatch(r"[A-Za-z0-9_\-]{1,64}\.json", _cfg_name):
    raise ValueError("config invalid: doar un nume de fisier .json din folderul config/")
with open(os.path.join(REPO_ROOT, "config", _cfg_name), encoding="utf-8") as f:
    CFG = json.load(f)
print("config:", _cfg_name)

dbutils.widgets.text("run_id", "dev-001", "run_id")
dbutils.widgets.text("catalog", CFG["catalog"], "catalog")
RUN_ID = dbutils.widgets.get("run_id").strip()
CATALOG = dbutils.widgets.get("catalog").strip()

# allowlist pentru identificatori folositi in SQL (nu pot fi parametrizati ca valori)
import re as _re
for _name, _val in (("run_id", RUN_ID), ("catalog", CATALOG)):
    if not _re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", _val):
        raise ValueError(f"{_name} invalid: doar litere, cifre, '_' si '-'")

BRONZE = f"{CATALOG}.{CFG['schemas']['bronze']}"
SILVER = f"{CATALOG}.{CFG['schemas']['silver']}"
GOLD = f"{CATALOG}.{CFG['schemas']['gold']}"

T_ANCHOR = f"{SILVER}.anchoring_candidates"
T_VALID = f"{GOLD}.validation_results"

print(f"run_id={RUN_ID}  catalog={CATALOG}  repo={REPO_ROOT}")

# COMMAND ----------

def table_exists(name: str) -> bool:
    return spark.catalog.tableExists(name)


def aoai_secrets():
    """Endpoint + cheie Azure OpenAI din Key Vault. Nu le printati si nu le logati.
    Daca in config "use_entra_id": true, nu se citeste cheia (autentificare fara cheie)."""
    e = CFG["embeddings"]
    endpoint = dbutils.secrets.get(e["secret_scope"], e["endpoint_secret"])
    if e.get("use_entra_id"):
        return endpoint, None
    return endpoint, dbutils.secrets.get(e["secret_scope"], e["key_secret"])   # esueaza explicit daca lipseste


def embedder_params() -> dict:
    """Parametri simpli (str/int) pentru providers.build_embedder, apelabil pe executori."""
    e = CFG["embeddings"]
    p = {"provider": e["provider"], "st_model": e["st_model"], "deployment": e["deployment"],
         "api_version": e["api_version"], "dimensions": e["dimensions"], "batch_size": e["batch_size"]}
    if e["provider"] == "azure_openai":
        p["endpoint"], p["key"] = aoai_secrets()
    return p


def llm_params() -> dict:
    """Parametri simpli pentru providers.build_llm. Secretele se citesc aici, pe driver."""
    a, e = CFG["anchoring"], CFG["embeddings"]
    p = {"provider": a["llm_provider"], "temperature": a["rerank_temperature"]}
    if a["llm_provider"] == "fake_test":
        return p
    if a["llm_provider"] == "azure_openai":
        p["endpoint"], p["key"] = aoai_secrets()
        p.update(deployment=a["rerank_deployment"], api_version=e["api_version"])
    else:
        p.update(base_url=a["llm_base_url"], model=a["llm_model"],
                 key=dbutils.secrets.get(e["secret_scope"], a["llm_key_secret"]))
    return p


def llm_name() -> str:
    a = CFG["anchoring"]
    if a["llm_provider"] == "fake_test":
        return "fake-llm-test-only"
    return a["rerank_deployment"] if a["llm_provider"] == "azure_openai" else a["llm_model"]


def snapshot_path(base: str, snapshot: str) -> str:
    """Folderul unui singur snapshot bronze (yyyy-MM-dd). Fara parametru: cel mai recent.
    Altfel Spark ar citi recursiv TOATE snapshot-urile si ar amesteca versiuni."""
    snapshot = (snapshot or "").strip()
    if snapshot:
        if not _re.fullmatch(r"\d{4}-\d{2}-\d{2}", snapshot):
            raise ValueError("snapshot trebuie sa fie yyyy-MM-dd")
        return base.rstrip("/") + "/" + snapshot + "/"
    dirs = sorted(f.path for f in dbutils.fs.ls(base) if f.isDir() and _re.search(r"\d{4}-\d{2}-\d{2}/?$", f.path))
    if not dirs:
        raise FileNotFoundError(f"niciun snapshot yyyy-MM-dd in {base}")
    return dirs[-1]


def load_tbox():
    """Intoarce (taxonomia completa, TBox-80, gold_parents, sursa_holdout).

    Holdout-ul oficial e gold.holdout (Membrul B). Pana exista, se foloseste silver.holdout_stub.
    """
    from tbox_ext.cso import Taxonomy
    topics = [(r.topic_id, r.label) for r in spark.table(f"{SILVER}.cso_topics").select("topic_id", "label").collect()]
    edges = [(r.src, r.rel, r.dst) for r in spark.table(f"{SILVER}.cso_edges").collect()]
    full = Taxonomy.from_edges(topics, edges)
    src = f"{GOLD}.holdout" if table_exists(f"{GOLD}.holdout") else f"{SILVER}.holdout_stub"
    hold = spark.table(src).collect()
    removed = set()
    gold = {}
    for r in hold:
        removed.add(r.topic_id)
        if r.gold_parents:
            gold[r.topic_id] = list(r.gold_parents)
    return full, full.without(removed), gold, src


def log_mlflow(params: dict, metrics: dict, run_name: str):
    """Trasabilitate: fiecare etapa logheaza parametrii si costul in MLflow (inclus in Databricks)."""
    try:
        import mlflow
        with mlflow.start_run(run_name=f"{RUN_ID}:{run_name}"):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
    except Exception as e:  # MLflow e optional; nu oprim pipeline-ul
        print("MLflow indisponibil:", type(e).__name__)
