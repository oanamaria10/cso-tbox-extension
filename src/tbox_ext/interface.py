"""Interfata dintre Membrul A si Membrul B: doua tabele Delta.

    A scrie, B citeste:  silver.anchoring_candidates
    B scrie, A citeste:  gold.validation_results

Schema e INGHETATA din S1. Orice schimbare: de comun acord + nota in DECISIONS.md.
Aceleasi definitii exista si in contracts/*.sql si contracts/*.schema.json.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

METHODS = ("B0", "B1", "B2", "B3", "B4")
EVAL_SETS = ("holdout_oracle", "discovered", "novel")
VERDICTS = ("accepted", "rejected", "duplicate_of")

ANCHORING_COLUMNS = {
    "run_id": "STRING NOT NULL",
    "eval_set": "STRING NOT NULL",
    "candidate_id": "STRING NOT NULL",
    "label": "STRING NOT NULL",
    "contexts": "ARRAY<STRING>",
    "context_sources": "ARRAY<STRING>",   # provenienta: ID-ul arXiv al fiecarui context, aliniat cu contexts
    "method": "STRING NOT NULL",
    "iteration": "INT NOT NULL",
    "rank": "INT NOT NULL",
    "parent_id": "STRING",            # NULL = LLM-ul a raspuns "none" (nu e concept CS / niciun parinte bun)
    "score": "DOUBLE",
    "llm_justification": "STRING",
    "created_at": "TIMESTAMP NOT NULL",
}

VALIDATION_COLUMNS = {
    "run_id": "STRING NOT NULL",
    "eval_set": "STRING NOT NULL",
    "candidate_id": "STRING NOT NULL",
    "method": "STRING NOT NULL",
    "iteration": "INT NOT NULL",
    "parent_id": "STRING NOT NULL",
    "verdict": "STRING NOT NULL",
    "duplicate_of": "STRING",
    "violated_axiom": "STRING",
    "explanation": "STRING",
    "forbidden_parents": "ARRAY<STRING>",
    "validated_at": "TIMESTAMP NOT NULL",
}


def ddl(table: str, columns: dict[str, str], partitioned_by: tuple[str, ...] = ()) -> str:
    cols = ",\n  ".join(f"{c} {t}" for c, t in columns.items())
    part = f"\nPARTITIONED BY ({', '.join(partitioned_by)})" if partitioned_by else ""
    return f"CREATE TABLE IF NOT EXISTS {table} (\n  {cols}\n) USING DELTA{part}"


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def anchoring_row(*, run_id: str, eval_set: str, candidate_id: str, label: str,
                  contexts: list[str], method: str, iteration: int, rank: int,
                  parent_id: str | None, score: float | None,
                  llm_justification: str | None = None,
                  context_sources: list[str] | None = None) -> dict[str, Any]:
    ctx = list(contexts or [])
    src = list(context_sources or [])
    if src and len(src) != len(ctx):
        raise ValueError("context_sources trebuie aliniat cu contexts (cate o sursa per context)")
    row = {"run_id": run_id, "eval_set": eval_set, "candidate_id": candidate_id, "label": label,
           "contexts": ctx, "context_sources": src, "method": method, "iteration": int(iteration),
           "rank": int(rank), "parent_id": parent_id,
           "score": None if score is None else float(score),
           "llm_justification": llm_justification, "created_at": now_utc()}
    check_anchoring_row(row)
    return row


def check_anchoring_row(row: dict[str, Any]) -> None:
    """Validare stricta (allowlist) inainte de scriere: o schema gresita strica munca lui B."""
    missing = [c for c in ANCHORING_COLUMNS if c not in row]
    if missing:
        raise ValueError(f"Coloane lipsa: {missing}")
    if row["method"] not in METHODS:
        raise ValueError(f"method invalid: {row['method']!r}")
    if row["eval_set"] not in EVAL_SETS:
        raise ValueError(f"eval_set invalid: {row['eval_set']!r}")
    if row["iteration"] < 0 or row["rank"] < 1:
        raise ValueError("iteration >= 0 si rank >= 1")
    if row["iteration"] > 0 and row["method"] != "B4":
        raise ValueError("Doar B4 (bucla inchisa) are iteratii > 0")


def validation_row(*, run_id: str, eval_set: str, candidate_id: str, method: str, iteration: int,
                   parent_id: str, verdict: str, duplicate_of: str | None = None,
                   violated_axiom: str | None = None, explanation: str | None = None,
                   forbidden_parents: list[str] | None = None) -> dict[str, Any]:
    if verdict not in VERDICTS:
        raise ValueError(f"verdict invalid: {verdict!r}")
    if verdict == "duplicate_of" and not duplicate_of:
        raise ValueError("verdict=duplicate_of cere coloana duplicate_of")
    return {"run_id": run_id, "eval_set": eval_set, "candidate_id": candidate_id, "method": method,
            "iteration": int(iteration), "parent_id": parent_id, "verdict": verdict,
            "duplicate_of": duplicate_of, "violated_axiom": violated_axiom,
            "explanation": explanation, "forbidden_parents": list(forbidden_parents or []),
            "validated_at": now_utc()}
