# Extinderea automata a ontologiei CSO cu concepte noi din arXiv

> **Incepe de aici:** [`docs/PLAN_SI_GHID.md`](docs/PLAN_SI_GHID.md) (planul si ghidul comun, pe intelesul tuturor).
> Pentru Membrul B: [`docs/PENTRU_MEMBRUL_B.md`](docs/PENTRU_MEMBRUL_B.md).
> Restul acestui README e referinta tehnica.

Proiect DDE (Distributed Data Engineering), echipa de 2. Sistemul gaseste in abstractele arXiv concepte
care lipsesc din **Computer Science Ontology (CSO)** si le incadreaza sub parintele corect.
Stratul **neuronal** (embeddings + LLM) propune parintele, iar stratul **simbolic** (OWL + reasoner) il verifica.
O respingere se intoarce cu motivul la LLM, care face o noua propunere (bucla inchisa).

```
ADF ──► ADLS bronze ──► Databricks (Spark) ──► silver ──► candidati ──► embeddings ──► ancorare B0/B1/B2/B4
                                                                                               │
                                     gold.validation_results ◄── validare OWL (Membrul B) ◄────┘
                                               │
                                               └──► re-ancorare (A) ──► validare ... (ADF Until, max 2 iteratii)
```

| Configuratie | Ce face |
|---|---|
| B0 | potrivire lexicala (baseline) |
| B1 | doar embeddings, top-1 |
| B2 | embeddings + reordonare LLM |
| B3 | B2 + validare simbolica (doar respinge) — obtinuta de B prin validarea randurilor B2 |
| B4 | B3 + bucla de re-ancorare |

## Structura repo-ului

```
config/project_config.json      parametri (categorii arXiv, ani, modele, k). FARA secrete.
contracts/                      schemele celor 2 tabele-interfata A <-> B (SQL + JSON Schema)
src/tbox_ext/                   logica in Python pur, testabila local
  text.py         normalizare, n-grame, propozitii
  cso.py          citire CSO, ierarhie, holdout surogat
  candidates.py   frecventa, C-value, contexte
  embeddings.py   Azure OpenAI embeddings (+ embedder fals pentru teste)
  anchoring.py    B0 lexical, B1 embeddings top-k
  rerank.py       B2: LLM alege parintele (iesire validata, fara ID-uri inventate)
  reanchor.py     B4: bucla inchisa
  interface.py    schemele tabelelor-interfata + validarea randurilor
  pipeline.py     tot fluxul A intr-un singur proces (pentru teste/depanare)
  validator_stub.py  validator SURROGAT pana livreaza B validatorul OWL
notebooks/member_a/             00–06: notebook-urile tale (format sursa Databricks)
notebooks/member_b/             surogatul de validare + ce are de facut colegul
adf/                            linked services, datasets, pipelines (JSON pentru ADF Git)
sample_data/                    date SINTETICE minuscule, doar pentru teste
tests/run_tests.py              teste locale (fara Azure)
```

## Ce face Membrul A (tu), notebook cu notebook

| Notebook | Intrare | Iesire | Partea distribuita |
|---|---|---|---|
| 00_setup | — | schemele UC + cele 2 tabele-interfata | — |
| 00b_download_arxiv | API Kaggle (token din Key Vault) | `bronze/arxiv/<data>/` | — (descarcare, pornita de ADF) |
| 01_arxiv_bronze_to_silver | `bronze/arxiv/*.json` | `silver.papers` (partitionat pe an), `silver.dq_papers` | citire, filtrare, curatare, deduplicare |
| 02_cso_bronze_to_silver | `bronze/cso/*.csv` | `silver.cso_topics`, `silver.cso_edges`, `silver.holdout_stub` | citirea triplelor |
| 03_extract_candidates | `silver.papers` | `silver.term_doc_freq`, `silver.candidates` | n-grame + groupBy, contexte cu broadcast |
| 04_embeddings | candidati + TBox-80 | `silver.embeddings` (cache), `silver.entity_vectors` | apeluri API paralele din executori |
| 05_anchoring | vectori | **`silver.anchoring_candidates`** | top-k pe partitii, LLM paralel |
| 06_reanchor | **`gold.validation_results`** | randuri B4 noi | LLM paralel |

## Pasii tai, in ordine

### 1. Local (fara Azure), ca sa intelegi codul

```bash
python sample_data/make_sample.py      # genereaza date sintetice
python tests/run_tests.py              # 9 teste, inclusiv bucla cap-coada cu LLM fals
```
Cifrele afisate de teste vin dintr-un embedder si un LLM **falsi**: verifica doar ca codul functioneaza.
Nu le puneti in paper.

### 2. Resursele Azure (o singura data)

Folositi aceeasi regiune peste tot (ex. `westeurope`; Azure OpenAI poate cere alta regiune, ex. `swedencentral`).

```bash
az group create -n rg-tbox -l westeurope

# ADLS Gen2 (hierarchical namespace = true) + containere
az storage account create -n <cont> -g rg-tbox -l westeurope --sku Standard_LRS --kind StorageV2 --hns true
for c in landing bronze silver gold; do az storage container create --account-name <cont> -n $c --auth-mode login; done

az keyvault create -n <kv> -g rg-tbox -l westeurope
```

Din portal (mai simplu decat din CLI):

1. **Azure Databricks**, tier *Premium* (necesar pentru Unity Catalog). Creati un **Access Connector for Azure Databricks**
   si dati-i rolul *Storage Blob Data Contributor* pe contul ADLS. In Catalog Explorer: *storage credential* + *external location*
   pentru `abfss://bronze@<cont>.dfs.core.windows.net/`.
2. **Azure Data Factory**. Dati identitatii ADF rolurile: *Storage Blob Data Contributor* (ADLS) si
   *Contributor* (workspace-ul Databricks). ADF nu citeste direct din Key Vault: secretele le citesc notebook-urile
   prin secret scope (aplicatia *AzureDatabricks* primeste *Key Vault Secrets User* pe Key Vault).
3. **Azure OpenAI** (prin Azure AI Foundry): doua deployment-uri — un model de embeddings (ex. `text-embedding-3-small`)
   si un model de chat mic si ieftin. Numele deployment-urilor le treceti in `config/project_config.json`
   (`embeddings.deployment`, `anchoring.rerank_deployment`). Daca modelul de chat nu accepta `temperature`,
   puneti `"rerank_temperature": null`.
4. **Secretele** in Key Vault (niciodata in cod):
   ```bash
   az keyvault secret set --vault-name <kv> -n aoai-endpoint --value "https://<resursa>.openai.azure.com/"
   az keyvault secret set --vault-name <kv> -n aoai-key --value "<cheia>"
   az keyvault secret set --vault-name <kv> -n kaggle-api-key --value "<tokenul KGAT_... de la Kaggle>"
   ```
   In Databricks creati secret scope-ul `kv-tbox` legat de Key Vault (pagina `https://<workspace>#secrets/createScope`).
5. **Cluster**: single node, runtime LTS, *auto-termination 20 min*. Librarii de cluster din PyPI: `openai` (1.x) si `azure-identity`.
   ADF ruleaza notebook-urile cu identitatea lui gestionata, deci: fie cluster *Standard* (shared) access mode,
   fie *Dedicated* atribuit identitatii ADF. Identitatea ADF mai are nevoie de: drepturi Unity Catalog pe catalogul
   `tbox_ext` (USE CATALOG, USE SCHEMA, CREATE TABLE, MODIFY, SELECT), READ pe secret scope-ul `kv-tbox`
   si acces de citire/rulare pe Git folder-ul cu notebook-uri.
6. **Buget**: setati o alerta de buget pe resource group (Cost Management), ca sa nu aveti surprize.

### 3. Codul in Databricks si ADF

1. Urcati repo-ul pe GitHub (public, bun pentru CV) si legati-l in Databricks ca **Git folder**.
2. Completati `<...>` din `config/project_config.json` si din `adf/linkedService/*.json`.
3. In ADF: *Manage → Git configuration* catre acelasi repo, folderul `adf/`. Pipeline-urile apar automat.
4. Parametrul `repo_path` din pipeline-uri = calea Git folder-ului din workspace, terminata cu `/notebooks/`.

### 4. Datele

- **CSO**: de pe pagina de descarcari CSO copiati calea fisierului CSV in parametrul `cso_relative_url` al `pl_01_ingest`.
  Verificati formatul (triple `"<s>","<p>","<o>"`); parserul accepta si URI-uri fara `<>`.
- **arXiv** (metadate Kaggle, CC0, cativa GB): `pl_01_ingest` porneste notebook-ul `00b_download_arxiv`
  (`arxiv_source = kaggle`), care descarca arhiva cu tokenul Kaggle din Key Vault (`Authorization: Bearer`)
  si o pune in `bronze/arxiv/<data>/`. Alternativ, JSON-ul urcat in `landing/arxiv/` (`arxiv_source = landing`).
- Fiecare ingestie scrie intr-un folder `yyyy-MM-dd` (data rularii ADF), iar notebook-urile 01/02 citesc doar acel
  snapshot (parametrul `snapshot`; gol = cel mai recent). Asa nu se amesteca versiuni diferite ale datelor.
- Pentru dezvoltare, restrangeti in config anii (ex. 2023–2024) si categoriile: rulari rapide si ieftine.
  Rularea finala o faceti pe intervalul complet ales.

### 5. Rularea

1. `00_setup` o data, manual.
2. `pl_01_ingest` din ADF (Trigger now) → verificati `silver.papers` si `silver.cso_topics`.
3. `pl_02_experiment` → candidati, embeddings, ancorare, validare (surogat pana livreaza B), bucla `Until`.
4. In MLflow (Experiments) gasiti, pe etape, tokenii si timpii: le folositi la sectiunea de cost/latenta.

Notebook-urile 03–06 au `retry: 0` in ADF: ele platesc apeluri LLM, iar o reluare automata le-ar plati din nou.
Daca unul pica, cititi eroarea si reporniti manual. Un candidat la care LLM-ul da eroare (ex. filtrul de continut)
nu opreste rularea: primeste ordinea din embeddings si e marcat `llm_valid = false`.
Parametrul ADF `max_iterations` trebuie sa fie egal cu `max_reanchor_iterations` din config (implicit 2).

Fiecare rulare are un `run_id`; toate tabelele sunt partitionate/filtrate pe el, deci puteti compara rulari
si reveni la una mai veche (Delta time travel).

## Modele: ce alegeti in config

| Cheie | Variante | Cand |
|---|---|---|
| `embeddings.provider` | `sentence_transformers` (implicit) | gratuit, ruleaza pe cluster; recomandat pe Azure for Students |
| | `azure_openai` | daca aveti cota Azure OpenAI pentru un model de embeddings |
| `anchoring.llm_provider` | `azure_openai` | deployment de chat in Azure (numele in `rerank_deployment`) |
| | `openai_compatible` | alt furnizor compatibil OpenAI: `llm_base_url`, `llm_model`, cheia in secretul `llm-key` |
| `anchoring.tau` | `null` sau un numar | pragul din Cursul 8; calibrati-l (vezi mai jos) |
| `anchoring.oracle_llm_sample` | `null` sau un numar | limiteaza apelurile LLM daca aveti cota mica |

**Calibrarea lui tau.** Rulati o data cu `tau = null`. Pe setul `holdout_oracle`, comparati scorul top-1 (B1)
pentru propunerile corecte vs gresite (Membrul B are etichetele). Alegeti tau unde incep sa domine cele gresite,
apoi rulati din nou. Graficul acoperire/precizie in functie de tau e un rezultat bun pentru paper.

## Doua medii: Databricks Free Edition (dezvoltare) si Azure (rularea finala)

Notebook-urile merg in ambele. In Free Edition: `catalog = "workspace"`, fisierele urcate intr-un Volume
(ex. `/Volumes/workspace/bronze/raw/arxiv/2026-12-14/`) si caile din `storage` puse pe acel Volume.
ADF nu poate porni notebook-uri in Free Edition, deci acolo le rulati manual, in ordine.
Free Edition nu e pentru rularea finala: nu are ADF si are limite de calcul si de acces la internet.

## Ce ii dai Membrului B si ce primesti

Vezi `contracts/` si `notebooks/member_b/README_MEMBER_B.md`. Pe scurt: tu scrii
`silver.anchoring_candidates`, B scrie `gold.validation_results` si `gold.holdout`. Pana sunt gata
piesele lui B, codul tau foloseste `silver.holdout_stub` si `11_validate_STUB`, cu aceleasi scheme.

## Securitate si reproductibilitate

- Fara chei in cod/config: Key Vault + secret scope; ADF si clusterul folosesc identitati gestionate.
- Iesirea LLM e tratata ca date nesigure: se accepta doar `O1..Ok` sau `none`, parsare cu `json.loads`.
- ID-uri cu SHA-256, contexte alese determinist, cache de embeddings dupa hash-ul textului.
- Embeddings-urile claselor se calculeaza doar din TBox-80, deci conceptele ascunse nu se scurg in model.

## Licente si surse

- CSO: CC BY 4.0, cso.kmi.open.ac.uk (citati versiunea folosita).
- Metadate arXiv: CC0, setul Cornell University de pe Kaggle.
- Declaratia de folosire AI ceruta de grila: „Instrumentele AI au fost utilizate pentru [sarcini]. Codul,
  afirmatiile si rezultatele generate au fost revizuite de autori. Rezultatele experimentale provin din pipeline-ul predat.”
