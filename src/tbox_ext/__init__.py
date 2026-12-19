"""tbox_ext: extinderea automata a TBox-ului CSO cu concepte noi din abstracte arXiv.

Modulele sunt Python pur (fara Spark), ca sa poata fi testate local.
Notebook-urile Databricks le apeleaza din interiorul functiilor Spark (mapInPandas / pandas UDF).

Partea Membrului A:  text, cso, candidates, embeddings, anchoring, rerank, reanchor
Interfata comuna:    interface (schemele celor doua tabele)
Partea Membrului B:  holdout, branches, owl_export, validator, evaluation
"""

__version__ = "0.1.0"
