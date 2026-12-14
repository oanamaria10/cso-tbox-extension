"""Calculul embeddings-urilor (stratul neuronal, partea 1).

- AzureOpenAIEmbedder: modelul real (ex. text-embedding-3-small), folosit in Databricks.
- HashingEmbedder:     DOAR pentru teste locale, fara retea. Nu e un model semantic;
                       rezultatele obtinute cu el NU au voie sa apara in paper.

Securitate: cheile nu se scriu niciodata in cod. Se primesc ca parametru (din Key Vault /
Databricks secret scope) sau se foloseste identitatea Entra ID (fara cheie).
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from .text import tokenize


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass
class UsageMeter:
    """Contorizeaza tokenii si timpul, pentru sectiunea de cost/latenta din paper."""
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    retries: int = 0
    failed: int = 0

    def as_dict(self) -> dict:
        return {"requests": self.requests, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 3),
                "retries": self.retries, "failed": self.failed}


@dataclass
class HashingEmbedder:
    """Embedder fals, determinist (feature hashing pe cuvinte si trigrame de caractere).
    Exista doar ca testele si notebook-urile sa poata rula fara Azure."""
    dim: int = 256
    model_name: str = "hashing-test-only"
    usage: UsageMeter = field(default_factory=UsageMeter)

    def _feats(self, text: str) -> list[str]:
        toks = tokenize(text)
        feats = list(toks)
        for t in toks:
            p = f"#{t}#"
            feats += [p[i:i + 3] for i in range(len(p) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._feats(t):
                h = int.from_bytes(hashlib.sha256(f.encode()).digest()[:8], "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        self.usage.requests += 1
        return l2_normalize(out)


class AzureOpenAIEmbedder:
    """Embeddings prin Azure OpenAI, cu batch-uri si reincercari la limitare (HTTP 429).

    Parametri:
        endpoint:   https://<resursa>.openai.azure.com/  (din Key Vault)
        deployment: numele deployment-ului creat in Azure (ex. "text-embedding-3-small")
        api_key:    optional; daca lipseste se foloseste Entra ID (DefaultAzureCredential)
        dimensions: dimensiune redusa (modelele text-embedding-3 o permit) -> mai putina memorie
    """

    def __init__(self, endpoint: str, deployment: str, api_version: str,
                 api_key: str | None = None, dimensions: int | None = 512,
                 batch_size: int = 128, max_attempts: int = 6):
        if not endpoint.startswith("https://"):
            raise ValueError("Endpoint-ul Azure OpenAI trebuie sa fie HTTPS.")
        from openai import AzureOpenAI  # import lazy: local nu e nevoie de pachet

        if api_key:
            self._client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key,
                                       api_version=api_version, max_retries=0)
        else:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            tp = get_bearer_token_provider(DefaultAzureCredential(),
                                           "https://cognitiveservices.azure.com/.default")
            self._client = AzureOpenAI(azure_endpoint=endpoint, azure_ad_token_provider=tp,
                                       api_version=api_version, max_retries=0)
        self.model_name = deployment
        self.dim = dimensions or 0
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.usage = UsageMeter()

    def _call(self, batch: list[str]):
        from openai import APIConnectionError, APIStatusError, RateLimitError
        delay = 2.0
        for attempt in range(1, self.max_attempts + 1):
            try:
                kw = {"model": self.model_name, "input": batch}
                if self.dimensions:
                    kw["dimensions"] = self.dimensions
                return self._client.embeddings.create(**kw)
            except (RateLimitError, APIConnectionError) as e:
                err = e
            except APIStatusError as e:
                if e.status_code < 500:
                    raise                      # 4xx (in afara de 429): eroare de configurare, nu reincercam
                err = e
            self.usage.retries += 1
            if attempt == self.max_attempts:
                raise err
            time.sleep(delay)
            delay = min(delay * 2, 60)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else "(empty)" for t in texts[i:i + self.batch_size]]
            t0 = time.perf_counter()
            resp = self._call(batch)
            self.usage.seconds += time.perf_counter() - t0
            self.usage.requests += 1
            if getattr(resp, "usage", None):
                self.usage.prompt_tokens += resp.usage.prompt_tokens or 0
            vecs.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        m = np.asarray(vecs, dtype=np.float32)
        self.dim = m.shape[1] if m.size else self.dim
        return l2_normalize(m)


def cosine_topk(queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k vecini prin produs scalar (vectorii sunt deja normalizati L2).
    Pentru ~20k candidati x ~11k clase x 512 dim se face pe bucati, ca sa nu ocupe prea multa memorie."""
    k = min(k, keys.shape[0])
    idx_all, sc_all = [], []
    step = max(1, int(2e7 // max(1, keys.shape[0])))
    for s in range(0, queries.shape[0], step):
        sims = queries[s:s + step] @ keys.T
        part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        rows = np.arange(sims.shape[0])[:, None]
        order = np.argsort(-sims[rows, part], axis=1)
        idx = part[rows, order]
        idx_all.append(idx)
        sc_all.append(sims[rows, idx])
    if not idx_all:
        return np.zeros((0, k), dtype=int), np.zeros((0, k), dtype=np.float32)
    return np.vstack(idx_all), np.vstack(sc_all)


def vector_dim_ok(v: Sequence[float]) -> bool:
    return len(v) > 0 and all(math.isfinite(x) for x in v)
