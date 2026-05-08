"""
ranking.py — Stage 15: Weighted scoring and top-1 candidate selection.

Formula (from architecture doc):
  Score = 0.35 × Semantic + 0.30 × BM25 + 0.35 × Fuzzy

Weights are read from config so they can be tuned without code changes.

Column-priority bonus
──────────────────────
A small tiebreaker bonus is added for matches achieved via a higher-priority
column (C1 > C2 > C3).  The bonus decays linearly: rank 0 → +0.005, rank 1 → 0, etc.
This never overrides the main score but resolves true ties.

For exact matches (is_exact=True) we short-circuit to score=1.0.
"""

from __future__ import annotations

import pandas as pd

from src.utils import cfg, get_logger

log = get_logger(__name__)

_COLUMN_PRIORITY_BONUS_BASE = 0.005  # per rank advantage (tiny, just for tiebreaking)


def _column_priority_bonus(rank: int) -> float:
    """rank=0 → max bonus, higher rank → smaller bonus."""
    return max(0.0, _COLUMN_PRIORITY_BONUS_BASE - rank * _COLUMN_PRIORITY_BONUS_BASE)


def compute_weighted_score(row: pd.Series) -> float:
    if row.get("is_exact", False):
        return 1.0

    w = cfg("scoring_weights", {})
    w_sem = w.get("semantic", 0.35)
    w_bm25 = w.get("bm25", 0.45)
    w_fuz = w.get("fuzzy", 0.35)

    sem_val = float(row.get("semantic_score", 0.0))
    bm25_val = float(row.get("bm25_score", 0.0))
    fuz_val = float(row.get("fuzzy_score", 0.0))

    # Because candidates are generated EITHER by BM25 or Semantic (the other score is 0),
    # we must normalize the weights so the maximum possible score can reach 1.0.
    if sem_val > 0:
        total_w = w_sem + w_fuz
        score = (w_sem * sem_val + w_fuz * fuz_val) / total_w
    elif bm25_val > 0:
        total_w = w_bm25 + w_fuz
        score = (w_bm25 * bm25_val + w_fuz * fuz_val) / total_w
    else:
        score = fuz_val
    score += _column_priority_bonus(int(row.get("best_column_rank", 99)))
    return min(score, 1.0)


def run_ranking(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Stage 15:
      1. Compute final weighted_score for every candidate pair.
      2. For each SAP row, keep only the top-1 candidate.
      3. Return the reduced DataFrame sorted by sap_row_idx.
    """
    log.info("Computing weighted scores…")
    scored_df = scored_df.copy()
    scored_df["weighted_score"] = scored_df.apply(compute_weighted_score, axis=1)

    log.info("Selecting top-1 candidate per SAP row…")
    ranked = (
        scored_df
        .sort_values("weighted_score", ascending=False)
        .groupby("sap_row_idx", sort=False)
        .first()
        .reset_index()
    )
    log.info(f"Ranking complete: {len(ranked):,} SAP rows with a top candidate.")
    return ranked
