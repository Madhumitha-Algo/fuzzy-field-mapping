"""
ranking.py — Stage 15: Weighted scoring and top-1 candidate selection.

UPDATED VERSION
────────────────
This version introduces STRICT BM25 filtering to reduce false positives.

Major Improvements
──────────────────
1. BM25-only matches are heavily penalized
2. Short-name acronym collisions are penalized
3. Generic token overlaps are penalized
4. Weak fuzzy agreement is capped aggressively
5. Semantic-supported matches are trusted more
6. Anchor-token validation added
7. Column-priority bonus retained
8. Exact matches still short-circuit to 1.0

Recommended Pairing
──────────────────
You SHOULD ALSO change retrieval.py:

OLD:
    "bm25_score": (v["score"] / mx),

NEW:
    "bm25_score": min(v["score"] / 100, 1.0),

Otherwise BM25 normalization will continue producing inflated scores.
"""

from __future__ import annotations

import pandas as pd

from src.utils import cfg, get_logger

log = get_logger(__name__)

_COLUMN_PRIORITY_BONUS_BASE = 0.005


# =========================================================
# COLUMN PRIORITY BONUS
# =========================================================

def _column_priority_bonus(rank: int) -> float:
    """
    rank=0 → max bonus
    higher rank → smaller bonus
    """
    return max(
        0.0,
        _COLUMN_PRIORITY_BONUS_BASE
        - rank * _COLUMN_PRIORITY_BONUS_BASE
    )


# =========================================================
# SAFE FLOAT
# =========================================================

def _safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


# =========================================================
# TOKEN HELPERS
# =========================================================

_GENERIC_TERMS = {
    "group",
    "holding",
    "holdings",
    "international",
    "global",
    "services",
    "solutions",
    "company",
    "companies",
    "corp",
    "corporation",
    "limited",
    "ltd",
    "inc",
    "plc",
    "sa",
    "llc",
    "gmbh",
    "management",
    "facility",
    "facilities",
    "cleaning",
}


def _normalize_tokens(text: str) -> set[str]:

    if not text:
        return set()

    return {
        t.strip().lower()
        for t in str(text).split()
        if t.strip()
    }


# =========================================================
# ANCHOR TOKEN VALIDATION
# =========================================================

def _has_anchor_token_match(row) -> bool:

    sap_parts = []

    for col in [
        "sap__ShipTo Desc",
        "sap__SoldTo Desc",
        "sap__DivisionNode Desc"
    ]:

        val = str(row.get(col, "")).lower()

        if val and val != "nan":
            sap_parts.append(val)

    sap_text = " ".join(sap_parts)

    sbti_text = str(
        row.get("sbti__company_name", "")
    ).lower()

    sap_tokens = [
        t.strip()
        for t in sap_text.split()
        if len(t.strip()) >= 2
    ]

    sbti_tokens = {
        t.strip()
        for t in sbti_text.split()
        if len(t.strip()) >= 2
    }

    # important short tokens / acronyms
    anchor_tokens = [
        t for t in sap_tokens
        if (
            len(t) <= 5
            and t not in _GENERIC_TERMS
        )
    ]

    # if no anchors exist, skip validation
    if not anchor_tokens:
        return True

    return any(
        t in sbti_tokens
        for t in anchor_tokens
    )


# =========================================================
# MAIN SCORING
# =========================================================

def compute_weighted_score(row: pd.Series) -> float:

    # =====================================================
    # EXACT MATCH SHORT-CIRCUIT
    # =====================================================

    if row.get("is_exact", False):
        return 1.0

    # =====================================================
    # CONFIG
    # =====================================================

    w = cfg("scoring_weights", {})

    w_sem = w.get("semantic", 0.55)
    w_bm25 = w.get("bm25", 0.20)
    w_fuz = w.get("fuzzy", 0.35)

    # =====================================================
    # SCORES
    # =====================================================

    sem_val = min(
        max(_safe_float(row.get("semantic_score", 0.0)), 0.0),
        1.0
    )

    bm25_val = min(
        max(_safe_float(row.get("bm25_score", 0.0)), 0.0),
        1.0
    )

    fuz_val = min(
        max(_safe_float(row.get("fuzzy_score", 0.0)), 0.0),
        1.0
    )

    ratio_val = min(
        max(_safe_float(row.get("ratio", 0.0)), 0.0),
        1.0
    )

    partial_val = min(
        max(_safe_float(row.get("partial_ratio", 0.0)), 0.0),
        1.0
    )

    token_sort_val = min(
        max(_safe_float(row.get("token_sort", 0.0)), 0.0),
        1.0
    )

    token_set_val = min(
        max(_safe_float(row.get("token_set", 0.0)), 0.0),
        1.0
    )

    jaro_val = min(
        max(_safe_float(row.get("jaro_winkler", 0.0)), 0.0),
        1.0
    )

    match_type = str(
        row.get("match_type", "")
    )

    total_w = w_sem + w_bm25 + w_fuz

    # =====================================================
    # TOKEN ANALYSIS
    # =====================================================

    sap_name = str(
        row.get("sap_name", "")
    ).lower()

    sbti_name = str(
        row.get("sbti_company_name", "")
    ).lower()

    sap_tokens = _normalize_tokens(sap_name)
    sbti_tokens = _normalize_tokens(sbti_name)

    overlap = sap_tokens & sbti_tokens

    meaningful_overlap = {
        t for t in overlap
        if t not in _GENERIC_TERMS
    }

    has_anchor_match = _has_anchor_token_match(row)

    # =====================================================
    # CASE 1
    # BM25 + SEMANTIC
    # BEST / MOST RELIABLE
    # =====================================================

    if sem_val > 0 and bm25_val > 0:

        score = (
            w_sem * sem_val
            + w_bm25 * bm25_val
            + w_fuz * fuz_val
        ) / total_w

        # slight boost for strong agreement
        if (
            sem_val >= 0.80
            and fuz_val >= 0.92
            and ratio_val >= 0.90
        ):
            score += 0.02

        # anchor validation
        if not has_anchor_match:
            score *= 0.70

    # =====================================================
    # CASE 2
    # SEMANTIC ONLY
    # =====================================================

    elif sem_val > 0:

        score = sem_val

        # reward only strong semantic + fuzzy agreement
        if (
            match_type == "SEMANTIC_ONLY"
            and sem_val >= 0.78
            and fuz_val >= 0.65
            and ratio_val >= 0.65
        ):
            score = min(score + 0.04, 1.0)

        # weak semantic penalty
        if sem_val < 0.65:
            score *= 0.75

        # anchor validation
        if not has_anchor_match:
            score *= 0.70

    # =====================================================
    # CASE 3
    # BM25 ONLY
    # DANGEROUS → STRICT PENALTIES
    # =====================================================

    elif bm25_val > 0:

        bm25_fuz_w = w_bm25 + w_fuz

        score = (
            w_bm25 * bm25_val
            + w_fuz * fuz_val
        ) / bm25_fuz_w

        # -------------------------------------------------
        # STRICT FUZZY REQUIREMENTS
        # -------------------------------------------------

        if (
            fuz_val < 0.92
            or ratio_val < 0.90
            or token_sort_val < 0.90
            or token_set_val < 0.90
            or jaro_val < 0.92
        ):
            score = min(score, 0.78)

        # -------------------------------------------------
        # MEDIUM QUALITY CAPS
        # -------------------------------------------------

        elif (
            ratio_val < 0.95
            and token_sort_val < 0.95
        ):
            score = min(score, 0.75)

        # -------------------------------------------------
        # SHORT NAME / ACRONYM PENALTY
        # -------------------------------------------------

        if len(sap_tokens) <= 2:
            score *= 0.85

        # -------------------------------------------------
        # NO MEANINGFUL TOKEN OVERLAP
        # -------------------------------------------------

        if len(meaningful_overlap) == 0:
            score *= 0.75

        # -------------------------------------------------
        # ONLY GENERIC TOKEN OVERLAP
        # -------------------------------------------------

        if overlap and overlap.issubset(_GENERIC_TERMS):
            score *= 0.70

        # -------------------------------------------------
        # VERY WEAK RATIO COMBINATIONS
        # -------------------------------------------------

        if (
            ratio_val < 0.85
            and partial_val < 0.90
        ):
            score *= 0.70

        # -------------------------------------------------
        # ANCHOR TOKEN VALIDATION
        # -------------------------------------------------

        if not has_anchor_match:
            score *= 0.60

        # -------------------------------------------------
        # HARD UPPER CAP FOR BM25_ONLY
        # -------------------------------------------------

        score = min(score, 0.84)

    # =====================================================
    # CASE 4
    # FUZZY ONLY
    # =====================================================

    else:

        score = fuz_val

        if fuz_val < 0.85:
            score *= 0.75

        if not has_anchor_match:
            score *= 0.65

    # =====================================================
    # FINAL PENALTIES
    # =====================================================

    # no meaningful overlap at all
    if (
        len(meaningful_overlap) == 0
        and sem_val < 0.70
    ):
        score *= 0.80

    # extremely short names are dangerous
    if (
        len(sap_tokens) == 1
        and sem_val < 0.75
    ):
        score *= 0.80

    # NHS / NORTH HIGHLAND style penalty
    if (
        "nhs" in sap_tokens
        and "nhs" not in sbti_tokens
    ):
        score *= 0.60

    # YUM / BERNER style penalty
    if (
        "yum" in sap_tokens
        and "yum" not in sbti_tokens
    ):
        score *= 0.60

    # facilities management generic mismatch
    if (
        "facilities" in sap_tokens
        and "facilities" not in sbti_tokens
    ):
        score *= 0.65

    # =====================================================
    # COLUMN PRIORITY BONUS
    # =====================================================

    score += _column_priority_bonus(
        int(row.get("best_column_rank", 99))
    )

    # =====================================================
    # FINAL CLAMP
    # =====================================================

    score = min(score, 1.0)
    score = max(score, 0.0)

    return score


# =========================================================
# RANKING PIPELINE
# =========================================================

def run_ranking(
    scored_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Stage 15:
      1. Compute final weighted_score
      2. Keep top-1 candidate per SAP row
      3. Return ranked DataFrame
    """

    log.info("Computing weighted scores…")

    scored_df = scored_df.copy()

    scored_df["weighted_score"] = scored_df.apply(
        compute_weighted_score,
        axis=1
    )

    log.info("Selecting top-1 candidate per SAP row…")

    ranked = (
        scored_df
        .sort_values(
            "weighted_score",
            ascending=False
        )
        .groupby(
            "sap_row_idx",
            sort=False
        )
        .first()
        .reset_index()
    )

    log.info(
        f"Ranking complete: "
        f"{len(ranked):,} SAP rows "
        f"with a top candidate."
    )

    return ranked