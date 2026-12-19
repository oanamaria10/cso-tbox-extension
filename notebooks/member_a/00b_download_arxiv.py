# Databricks notebook source
# MAGIC %md
# MAGIC # 00b · Descarcarea metadatelor arXiv de pe Kaggle direct in bronze
# MAGIC Pornit de Data Factory (`pl_01_ingest`), inainte de 01. Nimic nu trece prin laptop.
# MAGIC
# MAGIC De ce un notebook si nu o activitate Copy din ADF: tokenurile noi Kaggle (`KGAT_...`) se trimit ca
# MAGIC `Authorization: Bearer`, iar Kaggle raspunde cu o redirectionare catre un link semnat. Libraria `requests`
# MAGIC scoate antetul de autorizare la redirectionarea catre alt domeniu, cum trebuie; conectorul HTTP din ADF nu
# MAGIC garanteaza asta. Data Factory ramane cel care controleaza executia.
# MAGIC
# MAGIC Tokenul vine din Key Vault (secret scope), nu se afiseaza si nu se logheaza.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import datetime as _dt
import os
import shutil
import tempfile
import zipfile

import requests

A = CFG["arxiv"]
dbutils.widgets.text("snapshot", "", "snapshot (yyyy-MM-dd; gol = azi)")
snap = dbutils.widgets.get("snapshot").strip() or _dt.date.today().isoformat()
if not _re.fullmatch(r"\d{4}-\d{2}-\d{2}", snap):
    raise ValueError("snapshot trebuie sa fie yyyy-MM-dd")

dataset = A.get("kaggle_dataset", "Cornell-University/arxiv")
if not _re.fullmatch(r"[A-Za-z0-9_\-]+/[A-Za-z0-9_\-]+", dataset):
    raise ValueError("kaggle_dataset invalid")
url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}"
target_dir = CFG["storage"]["arxiv_bronze_path"].rstrip("/") + f"/{snap}/"
print("sursa:", url)
print("destinatie:", target_dir)

# COMMAND ----------

token = dbutils.secrets.get(CFG["embeddings"]["secret_scope"], A.get("kaggle_secret", "kaggle-api-key"))
# Spatiul de lucru: un Volume Unity Catalog (merge si pe serverless, unde discul local e mic).
# Pe un cluster clasic s-ar putea folosi si /local_disk0, dar Volume-ul merge peste tot.
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{CFG['schemas']['bronze']}.raw")
vol_root = f"/Volumes/{CATALOG}/{CFG['schemas']['bronze']}/raw"
work = os.path.join(vol_root, f"tmp_arxiv_{snap}")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, exist_ok=True)
zip_path = os.path.join(work, "arxiv.zip")

with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=(30, 600)) as r:
    if r.status_code in (401, 403):
        raise PermissionError(f"Kaggle a refuzat accesul (HTTP {r.status_code}): verificati tokenul din Key Vault")
    r.raise_for_status()
    with open(zip_path, "wb") as f:
        shutil.copyfileobj(r.raw, f, length=16 * 1024 * 1024)
del token
size_zip = os.path.getsize(zip_path)
print(f"arhiva descarcata: {size_zip / 1e9:.2f} GB")

# COMMAND ----------

# Dezarhivare in Volume, apoi copiere in ADLS (bronze/arxiv/<snapshot>/)
with zipfile.ZipFile(zip_path) as z:
    members = [m for m in z.namelist() if m.endswith(".json") and not m.startswith(("/", "..")) and ".." not in m]
    if not members:
        raise ValueError(f"arhiva nu contine niciun .json: {z.namelist()[:5]}")
    copied = []
    for m in members:
        local = os.path.join(work, os.path.basename(m))
        with z.open(m) as src, open(local, "wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        dbutils.fs.cp(local, target_dir + os.path.basename(m))
        copied.append((os.path.basename(m), os.path.getsize(local)))
        os.remove(local)
os.remove(zip_path)
shutil.rmtree(work, ignore_errors=True)

# Verificare minima: primul rand e un articol arXiv cu id si abstract
first = spark.read.text(target_dir).limit(1).collect()[0][0]
rec = json.loads(first)
assert "id" in rec and "abstract" in rec, "fisierul nu are formatul asteptat al metadatelor arXiv"
for name, size in copied:
    print(f"copiat: {name}  {size / 1e9:.2f} GB")
dbutils.notebook.exit(json.dumps({"snapshot": snap, "files": [n for n, _ in copied],
                                  "bytes": sum(s for _, s in copied)}))
