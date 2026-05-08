"""
fuzzy.py — Stage 14: Compute string similarity features for candidate pairs.

OPTIMIZED VERSION
─────────────────
Major improvements:
- fixes JaroWinkler crash
- avoids expensive pandas .loc per loop
- avoids iterrows()
- caches repeated SAP/SBTI row lookups
- skips obvious empty comparisons
- much faster for 1M+ candidate pairs
"""

from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from src.utils import cfg, get_logger

log = get_logger(__name__)

# =====================================================
# METRIC WEIGHTS
# =====================================================

_METRIC_WEIGHTS = {
    "ratio": 0.20,
    "partial_ratio": 0.20,
    "token_sort": 0.20,
    "token_set": 0.20,
    "jaro_winkler": 0.20,
}


# =====================================================
# FUZZY FEATURES
# =====================================================

def compute_fuzzy_features(
    s1: str,
    s2: str
) -> dict[str, float]:

    """
    Return fuzzy metrics in [0,1].
    """

    if not s1 or not s2:

        return {
            k: 0.0
            for k in _METRIC_WEIGHTS
        }

    return {

        "ratio":
            fuzz.ratio(s1, s2) / 100.0,

        "partial_ratio":
            fuzz.partial_ratio(s1, s2) / 100.0,

        "token_sort":
            fuzz.token_sort_ratio(s1, s2) / 100.0,

        "token_set":
            fuzz.token_set_ratio(s1, s2) / 100.0,

        "jaro_winkler":
            JaroWinkler.similarity(s1, s2),
    }


# =====================================================
# AGGREGATE SCORE
# =====================================================

def aggregate_fuzzy_score(
    features: dict[str, float]
) -> float:

    return sum(
        _METRIC_WEIGHTS[k] * v
        for k, v in features.items()
    )


# =====================================================
# BEST COLUMN MATCH
# =====================================================

def best_fuzzy_score_for_pair(
    sap_row: dict,
    sbti_row: dict,
) -> tuple[float, dict[str, float], str, str]:

    """
    Compare all configured SAP/SBTI columns.
    Keep best score.
    """

    sap_cols = cfg(
        "sap.match_columns",
        []
    )

    sbti_cols = cfg(
        "sbti.match_columns",
        []
    )

    best_score = -1.0

    best_features = {
        k: 0.0
        for k in _METRIC_WEIGHTS
    }

    best_sap_col = ""
    best_sbti_col = ""

    for sap_col in sap_cols:

        s1 = sap_row.get(
            f"norm_{sap_col}",
            ""
        )

        if not s1:
            continue

        for sbti_col in sbti_cols:

            s2 = sbti_row.get(
                f"norm_{sbti_col}",
                ""
            )

            if not s2:
                continue

            features = compute_fuzzy_features(
                s1,
                s2
            )

            score = aggregate_fuzzy_score(
                features
            )

            if score > best_score:

                best_score = score
                best_features = features
                best_sap_col = sap_col
                best_sbti_col = sbti_col

    if best_score < 0:

        best_score = 0.0

    return (
        best_score,
        best_features,
        best_sap_col,
        best_sbti_col,
    )


# =====================================================
# MAIN
# =====================================================

def run_fuzzy_computation(
    candidates_df: pd.DataFrame,
    sap_df: pd.DataFrame,
    sbti_df: pd.DataFrame,
) -> pd.DataFrame:

    """
    Stage 14 fuzzy computation.
    """

    log.info(
        f"Computing fuzzy features for "
        f"{len(candidates_df):,} candidate pairs…"
    )

    # =================================================
    # CONVERT DATAFRAMES TO FAST LOOKUP DICTS
    # =================================================

    log.info(
        "Building row lookup caches..."
    )

    sap_lookup = (
        sap_df.to_dict("index")
    )

    sbti_lookup = (
        sbti_df.to_dict("index")
    )

    # =================================================
    # MAIN LOOP
    # =================================================

    records = []

    total = len(candidates_df)

    for idx, row in enumerate(

        candidates_df.itertuples(index=False)

    ):

        sap_idx = int(row.sap_row_idx)

        sbti_idx = int(row.sbti_row_idx)

        sap_row = sap_lookup.get(
            sap_idx
        )

        sbti_row = sbti_lookup.get(
            sbti_idx
        )

        if sap_row is None or sbti_row is None:
            continue

        (
            best_score,
            features,
            sap_col,
            sbti_col

        ) = best_fuzzy_score_for_pair(
            sap_row,
            sbti_row
        )

        records.append({

            "sap_row_idx":
                sap_idx,

            "sbti_row_idx":
                sbti_idx,

            "is_exact":
                row.is_exact,

            "matched_column":
                row.matched_column,

            "bm25_score":
                row.bm25_score,

            "semantic_score":
                row.semantic_score,

            "best_column_rank":
                row.best_column_rank,

            "match_type":
                row.match_type,

            "fuzzy_score":
                best_score,

            "ratio":
                features["ratio"],

            "partial_ratio":
                features["partial_ratio"],

            "token_sort":
                features["token_sort"],

            "token_set":
                features["token_set"],

            "jaro_winkler":
                features["jaro_winkler"],

            "fuzzy_sap_col":
                sap_col,

            "fuzzy_sbti_col":
                sbti_col,
        })

        # =============================================
        # LOGGING
        # =============================================

        if idx % 50000 == 0 and idx > 0:

            log.info(
                f"Fuzzy processed: "
                f"{idx:,}/{total:,}"
            )

    # =================================================
    # OUTPUT
    # =================================================

    result_df = pd.DataFrame(records)

    log.info(
        "Fuzzy computation complete."
    )

    return result_df