"""
output.py — Stages 16–18: Classify matches, join datasets, export CSVs.

Classification thresholds (from config):
  Auto-Accept   : weighted_score > auto_accept
  Review Queue  : auto_accept >= score > review_lower
  No Match      : score <= review_lower

Outputs:
  output/final_joined_dataset.csv
  output/review_queue.csv
  output/exact_matches.csv
"""

from __future__ import annotations

import pandas as pd

from src.utils import cfg, abs_path, ensure_dir, get_logger

log = get_logger(__name__)

LABEL_ACCEPT = "Auto-Accept"
LABEL_REVIEW = "Review"
LABEL_NO_MATCH = "No-Match"


# ──────────────────────────────────────────────────────────────────────────────
# Classification
# ──────────────────────────────────────────────────────────────────────────────

def classify(score: float) -> str:

    auto_accept = cfg(
        "thresholds.auto_accept",
        0.92
    )

    review_lower = cfg(
        "thresholds.review_lower",
        0.75
    )

    if score > auto_accept:
        return LABEL_ACCEPT

    elif score >= review_lower:
        return LABEL_REVIEW

    return LABEL_NO_MATCH


# ──────────────────────────────────────────────────────────────────────────────
# Join helper
# ──────────────────────────────────────────────────────────────────────────────

def _join_datasets(
    ranked_df: pd.DataFrame,
    sap_df: pd.DataFrame,
    sbti_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge ranked candidates with original SAP and SBTI rows.
    Prefix columns:
      sap__<col>
      sbti__<col>
    """

    sap_renamed = (
        sap_df
        .add_prefix("sap__")
        .rename(
            columns={
                "sap___source": "_sap_source"
            }
        )
    )

    sbti_renamed = (
        sbti_df
        .add_prefix("sbti__")
        .rename(
            columns={
                "sbti___source": "_sbti_source"
            }
        )
    )

    joined = (
        ranked_df
        .merge(
            sap_renamed
            .reset_index()
            .rename(
                columns={
                    "index": "sap_row_idx"
                }
            ),
            on="sap_row_idx",
            how="left",
        )
        .merge(
            sbti_renamed
            .reset_index()
            .rename(
                columns={
                    "index": "sbti_row_idx"
                }
            ),
            on="sbti_row_idx",
            how="left",
        )
    )

    return joined


def _join_sap_base(
    match_df: pd.DataFrame,
    sap_df: pd.DataFrame,
    sbti_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge starting from SAP dataset (LEFT JOIN) so all SAP rows are preserved.
    Unmatched rows will have NaNs for SBTI and match columns.
    """
    sap_renamed = sap_df.add_prefix("sap__").rename(columns={"sap___source": "_sap_source"})
    sbti_renamed = sbti_df.add_prefix("sbti__").rename(columns={"sbti___source": "_sbti_source"})

    match_dedup = match_df.drop_duplicates(subset=["sap_row_idx"])

    joined = sap_renamed.reset_index().rename(columns={"index": "sap_row_idx"})
    joined = joined.merge(match_dedup, on="sap_row_idx", how="left")
    joined = joined.merge(
        sbti_renamed.reset_index().rename(columns={"index": "sbti_row_idx"}),
        on="sbti_row_idx",
        how="left"
    )

    if "match_type" in joined.columns:
        joined["match_type"] = joined["match_type"].fillna("UNMATCHED")
    
    if "is_exact" in joined.columns:
        joined["is_exact"] = joined["is_exact"].fillna(False)

    return joined


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_output(
    ranked_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    sap_df: pd.DataFrame,
    sbti_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Stages 16–18:
      - Classify each match
      - Join with source datasets
      - Export CSVs

    Returns:
      final_df,
      review_df
    """

    ranked_df = ranked_df.copy()

    # =================================================
    # DIAGNOSTICS
    # =================================================

    if "match_type" in ranked_df.columns:

        log.info(
            "\nMatch type distribution:"
        )

        log.info(
            "\n"
            + ranked_df["match_type"]
            .value_counts()
            .to_string()
        )

        log.info(
            "\nWeighted score statistics:"
        )

        try:

            stats = (
                ranked_df
                .groupby("match_type")[
                    "weighted_score"
                ]
                .describe()
            )

            log.info("\n" + stats.to_string())

        except Exception:
            pass

    # =================================================
    # CLASSIFICATION
    # =================================================

    ranked_df["match_label"] = (
        ranked_df["weighted_score"]
        .apply(classify)
    )

    # =================================================
    # JOIN
    # =================================================

    joined = _join_datasets(
        ranked_df,
        sap_df,
        sbti_df
    )

    # =================================================
    # COLUMN ORDERING
    # =================================================

    score_cols = [
        "weighted_score",
        "match_label",
        "match_type",
        "is_exact",
        "semantic_score",
        "bm25_score",
        "fuzzy_score",
        "ratio",
        "partial_ratio",
        "token_sort",
        "token_set",
        "jaro_winkler",
        "fuzzy_sap_col",
        "fuzzy_sbti_col",
        "matched_column",
        "best_column_rank",
    ]

    score_cols = [
        c for c in score_cols
        if c in joined.columns
    ]

    other_cols = [
        c for c in joined.columns
        if c not in score_cols
        and c not in (
            "sap_row_idx",
            "sbti_row_idx",
        )
    ]

    ordered_cols = (
        score_cols
        + ["sap_row_idx", "sbti_row_idx"]
        + other_cols
    )

    joined = joined[ordered_cols]

    # =================================================
    # OUTPUT PATHS
    # =================================================

    final_path = abs_path(cfg("output.final_dataset", "output/final_joined_dataset.csv"))
    review_path = abs_path(cfg("output.review_queue", "output/review_queue.csv"))
    exact_path = abs_path("output/exact_matches.csv")
    bm25_path = abs_path("output/bm25_matches.csv")
    semantic_path = abs_path("output/semantic_matches.csv")
    unmatched_path = abs_path("output/unmatched.csv")

    ensure_dir(final_path.parent)

    # =================================================
    # EXACT MATCHES (From all candidates, Deduplicated)
    # =================================================

    exact_df = candidates_df[candidates_df["match_type"] == "EXACT"].copy()
    exact_df = exact_df.drop_duplicates(subset=["sap_row_idx"])
    full_exact_joined = _join_sap_base(exact_df, sap_df, sbti_df)
    full_exact_joined.to_csv(exact_path, index=False)
    log.info(f"Exact unique matches ({len(exact_df):,} matched SAP rows) + unmatched SAP rows → {exact_path}")

    # =================================================
    # BM25 MATCHES (From all candidates, Deduplicated)
    # =================================================

    bm25_df = candidates_df[candidates_df["match_type"] == "BM25_ONLY"].copy()
    if not bm25_df.empty:
        bm25_df = bm25_df.sort_values("bm25_score", ascending=False).drop_duplicates(subset=["sap_row_idx"])
        _join_datasets(bm25_df, sap_df, sbti_df).to_csv(bm25_path, index=False)
    log.info(f"BM25 unique matches ({len(bm25_df):,} rows) → {bm25_path}")

    # =================================================
    # SEMANTIC MATCHES (From all candidates, Deduplicated)
    # =================================================

    semantic_df = candidates_df[candidates_df["match_type"] == "SEMANTIC_ONLY"].copy()
    if not semantic_df.empty:
        semantic_df = semantic_df.sort_values("semantic_score", ascending=False).drop_duplicates(subset=["sap_row_idx"])
        _join_datasets(semantic_df, sap_df, sbti_df).to_csv(semantic_path, index=False)
    log.info(f"Semantic unique matches ({len(semantic_df):,} rows) → {semantic_path}")

    # =================================================
    # UNMATCHED (SAP Rows with no acceptable top match)
    # =================================================
    matched_sap_indices = ranked_df["sap_row_idx"].unique()
    no_candidate_df = sap_df[~sap_df.index.isin(matched_sap_indices)].copy()

    no_match_joined = joined[
        joined["match_label"] == LABEL_NO_MATCH
    ].copy()

    if not no_candidate_df.empty:
        # For no-candidate rows, just add SAP columns, no SBTI data
        sap_renamed = no_candidate_df.add_prefix("sap__").rename(columns={"sap___source": "_sap_source"})
        sap_renamed = sap_renamed.reset_index().rename(columns={"index": "sap_row_idx"})
        
        # Add match metadata columns
        sap_renamed["sbti_row_idx"] = None
        sap_renamed["weighted_score"] = 0.0
        sap_renamed["match_label"] = LABEL_NO_MATCH
        sap_renamed["match_type"] = "UNMATCHED"
        sap_renamed["is_exact"] = False
        sap_renamed["semantic_score"] = 0.0
        sap_renamed["bm25_score"] = 0.0
        sap_renamed["fuzzy_score"] = 0.0
        sap_renamed["ratio"] = 0.0
        sap_renamed["partial_ratio"] = 0.0
        sap_renamed["token_sort"] = 0.0
        sap_renamed["token_set"] = 0.0
        sap_renamed["jaro_winkler"] = 0.0
        sap_renamed["fuzzy_sap_col"] = None
        sap_renamed["fuzzy_sbti_col"] = None
        sap_renamed["matched_column"] = None
        sap_renamed["best_column_rank"] = None
        
        no_candidate_joined = sap_renamed
        
        unmatched_df = pd.concat(
            [no_match_joined, no_candidate_joined],
            ignore_index=True,
            sort=False,
        )
    else:
        unmatched_df = no_match_joined

    unmatched_df.to_csv(unmatched_path, index=False)
    log.info(
        f"Unmatched SAP rows (no top match or no candidate): "
        f"{len(unmatched_df):,} rows → {unmatched_path}"
    )

    # =================================================
    # FINAL ACCEPTED
    # =================================================

    final_df = joined[
        joined["match_label"] == LABEL_ACCEPT
    ].copy()

    final_df.to_csv(
        final_path,
        index=False
    )

    log.info(
        f"Final joined dataset "
        f"({len(final_df):,} rows) "
        f"→ {final_path}"
    )

    # =================================================
    # REVIEW QUEUE
    # =================================================

    review_df = joined[
        joined["match_label"] == LABEL_REVIEW
    ].copy()

    review_df.to_csv(
        review_path,
        index=False
    )

    log.info(
        f"Review queue "
        f"({len(review_df):,} rows) "
        f"→ {review_path}"
    )

    # =================================================
    # SUMMARY
    # =================================================

    counts = (
        joined["match_label"]
        .value_counts()
        .to_dict()
    )

    log.info(
        f"Classification summary: "
        f"Auto-Accept="
        f"{counts.get(LABEL_ACCEPT, 0)}, "
        f"Review="
        f"{counts.get(LABEL_REVIEW, 0)}, "
        f"No-Match="
        f"{counts.get(LABEL_NO_MATCH, 0)}"
    )

    return final_df, review_df, unmatched_df