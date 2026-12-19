"""Alegerea furnizorului de modele, din configurare (fara cod schimbat in notebook-uri).

De ce: pe un abonament Azure for Students, cota Azure OpenAI poate fi foarte mica sau zero.
Proiectul trebuie sa poata rula si asa:
  embeddings: "azure_openai"          -> AzureOpenAIEmbedder (API, platit pe tokeni)
              "sentence_transformers" -> model open-source rulat chiar pe clusterul Databricks (gratuit, CPU)
  LLM:        "azure_openai"          -> AzureChatLLM pe un deployment Azure OpenAI
              "openai_compatible"     -> orice API compatibil OpenAI (base_url + cheie + model)

Functiile primesc doar parametri simpli (str/int), ca sa poata fi apelate pe executori Spark.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .embeddings import AzureOpenAIEmbedder, UsageMeter, l2_normalize
from .rerank import AzureChatLLM


@dataclass
class SentenceTransformerEmbedder:
    """Embeddings cu un model open-source (ex. sentence-transformers/all-MiniLM-L6-v2, 384 dim).
    Ruleaza pe CPU, in executori; modelul se descarca o data per executor de pe Hugging Face."""
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    usage: UsageMeter = field(default_factory=UsageMeter)

    def __post_init__(self):
        from sentence_transformers import SentenceTransformer  # import lazy
        self._m = SentenceTransformer(self.model_id, device="cpu")
        self.model_name = self.model_id
        self.dim = int(self._m.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        t0 = time.perf_counter()
        v = self._m.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)
        self.usage.seconds += time.perf_counter() - t0
        self.usage.requests += 1
        return l2_normalize(np.asarray(v, dtype=np.float32))


def embedder_model_name(p: dict) -> str:
    """Numele cu care se cache-uiesc vectorii (diferit per furnizor si model)."""
    if p["provider"] == "hashing_test":
        return "hashing-test-only"
    return p["st_model"] if p["provider"] == "sentence_transformers" else p["deployment"]


def build_embedder(p: dict):
    if p["provider"] == "hashing_test":          # DOAR pentru a incerca notebook-urile fara niciun model
        from .embeddings import HashingEmbedder
        return HashingEmbedder(dim=256)
    if p["provider"] == "sentence_transformers":
        return SentenceTransformerEmbedder(p["st_model"], p.get("batch_size", 64))
    if p["provider"] == "azure_openai":
        return AzureOpenAIEmbedder(p["endpoint"], p["deployment"], p["api_version"], p.get("key"),
                                   p.get("dimensions"), p.get("batch_size", 128))
    raise ValueError(f"furnizor de embeddings necunoscut: {p['provider']!r}")


def build_llm(p: dict):
    if p["provider"] == "fake_test":             # DOAR pentru a incerca notebook-urile fara niciun model
        from .rerank import FakeLLM
        return FakeLLM()
    if p["provider"] == "azure_openai":
        return AzureChatLLM(p["endpoint"], p["deployment"], p["api_version"], p.get("key"),
                            p.get("temperature"))
    if p["provider"] == "openai_compatible":
        return AzureChatLLM.openai_compatible(p["base_url"], p["model"], p["key"], p.get("temperature"))
    raise ValueError(f"furnizor LLM necunoscut: {p['provider']!r}")
