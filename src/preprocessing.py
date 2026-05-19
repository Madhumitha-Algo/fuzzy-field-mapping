"""
preprocessing.py — Stage 1 & 2: Load raw CSV datasets, normalise name columns.

Priority-aware loading
───────────────────────
Both SAP and SBTI configs list `match_columns` in priority order (index 0 = highest).
This module:
  1. Loads the raw files.
  2. Normalises every match column in place.
  3. Deduplicates within each dataset on the primary match column.
  4. Persists snapshots for debugging.
  5. Builds unique SAP query tables.

Normalization improvements:
  - Unicode normalization
  - Accent stripping
  - Strong punctuation cleanup
  - Symbol normalization
  - SAP prefix cleanup
  - Legal suffix removal
"""

import re
import unicodedata
import pandas as pd
from pathlib import Path

from src.utils import cfg, abs_path, ensure_dir, get_logger

log = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_suffix_pattern() -> re.Pattern:
    suffixes = cfg("normalization.legal_suffixes", [])
    combined = "|".join(suffixes)
    return re.compile(combined, re.IGNORECASE)


_SUFFIX_RE: re.Pattern | None = None

# Aggressive punctuation removal
_PUNCT_RE = re.compile(r"[^a-z0-9\s]")

_WHITESPACE_RE = re.compile(r"\s+")


def _suffix_pattern() -> re.Pattern:
    global _SUFFIX_RE
    if _SUFFIX_RE is None:
        _SUFFIX_RE = _build_suffix_pattern()
    return _SUFFIX_RE


SAP_PREFIX_NOISE = re.compile(
    r"""^(
        \(CASH\)\s*         |
        CASH\s+             |
        CMPS\s*[-–]\s*      |
        ARMK\s+             |
        APPEL\s+            |
        ID\s*\(CASH\)\s*    |
        [#*\+]+\s*          |
        \*+[A-Z]{0,3}\s+    |
        \(\w+\)\s*
    )""",
    re.IGNORECASE | re.VERBOSE,
)


# ──────────────────────────────────────────────────────────────────────────────
# Normalization
# ──────────────────────────────────────────────────────────────────────────────

def normalise_name(raw: str | None, source: str = "") -> str:
    """
    Strong company-name normalization.

    Steps:
      1. lowercase
      2. unicode normalization
      3. remove SAP prefix noise
      4. normalize symbols
      5. remove legal suffixes
      6. remove punctuation
      7. collapse whitespace
    """

    if not isinstance(raw, str) or not raw.strip():
        return ""

    # -------------------------------------------------
    # Lowercase
    # -------------------------------------------------

    text = raw.lower()

    # -------------------------------------------------
    # Unicode normalization
    # Converts:
    #   Nestlé -> nestle
    #   HÄMEENKYRÖ -> hameenkyro
    # -------------------------------------------------

    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")

    # -------------------------------------------------
    # SAP-specific cleanup
    # -------------------------------------------------

    if source.lower() == "sap":
        text = SAP_PREFIX_NOISE.sub("", text)

    # -------------------------------------------------
    # Normalize symbols
    # -------------------------------------------------

    text = text.replace("&", " and ")
    text = text.replace("@", " at ")
    text = text.replace("+", " and ")

    # -------------------------------------------------
    # Remove legal suffixes
    # -------------------------------------------------

    text = _suffix_pattern().sub(" ", text)

    # -------------------------------------------------
    # Remove punctuation aggressively
    # -------------------------------------------------

    text = _PUNCT_RE.sub(" ", text)

    # -------------------------------------------------
    # Collapse whitespace
    # -------------------------------------------------

    text = _WHITESPACE_RE.sub(" ", text).strip()

    return text


def normalise_column(series: pd.Series, source: str = "") -> pd.Series:
    """Vectorized normalization over entire column."""
    return series.fillna("").apply(lambda x: normalise_name(x, source))


# ──────────────────────────────────────────────────────────────────────────────
# Dataset loader
# ──────────────────────────────────────────────────────────────────────────────

def _load_dataset(dataset_key: str) -> pd.DataFrame:
    """
    Load one dataset from config.

    Reads:
      - id column
      - match columns
      - extra columns

    Normalizes all match columns.
    """

    file_path = abs_path(cfg(f"{dataset_key}.file_path"))

    id_col = cfg(f"{dataset_key}.id_column")

    match_cols = cfg(f"{dataset_key}.match_columns", [])

    extra_cols = cfg(f"{dataset_key}.extra_columns", [])

    if not match_cols:
        raise ValueError(
            f"No match_columns configured for '{dataset_key}'."
        )

    all_cols = [id_col] + match_cols + extra_cols

    log.info(f"Loading {dataset_key.upper()} from {file_path}")

    df = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False
    )

    missing = [c for c in all_cols if c not in df.columns]

    if missing:
        raise KeyError(
            f"[{dataset_key}] Columns not found in file: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Keep original dataframe intact
    df = df.copy()

    # -------------------------------------------------
    # Normalize all configured match columns
    # -------------------------------------------------

    for col in match_cols:
        df[f"norm_{col}"] = normalise_column(
            df[col],
            dataset_key
        )

    df["_source"] = dataset_key

    log.info(
        f"  Loaded {len(df):,} rows, "
        f"{len(match_cols)} match column(s)."
    )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Deduplication
# ──────────────────────────────────────────────────────────────────────────────

def _deduplicate(
    df: pd.DataFrame,
    primary_norm_col: str,
    dataset_key: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deduplicate using primary normalized column.

    Returns:
      (deduped_df, dropped_duplicates_df)
    """

    before = len(df)

    mask_keep = ~df.duplicated(
        subset=[primary_norm_col],
        keep="first"
    )

    df_deduped = df[mask_keep].reset_index(drop=True)

    df_dropped = df[~mask_keep].reset_index(drop=True)

    after = len(df_deduped)

    log.info(
        f"  [{dataset_key}] Dedup on '{primary_norm_col}': "
        f"{before:,} → {after:,} rows "
        f"(dropped {before-after:,})"
    )

    return df_deduped, df_dropped


# ──────────────────────────────────────────────────────────────────────────────
# Build SAP query tables
# ──────────────────────────────────────────────────────────────────────────────

def build_unique_sap_queries(
    sap_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Build unique SAP query table with multi-column fallback.
    """

    match_cols = cfg(
        "sap.match_columns",
        []
    )

    if len(match_cols) < 2:

        log.warning(
            "Less than 2 match columns configured. "
            "Using primary only."
        )

        primary_col = match_cols[0]

        norm_col = f"norm_{primary_col}"

        unique_query_df = (
            sap_df[[norm_col]]
            .drop_duplicates()
            .reset_index(drop=True)
            .rename(columns={norm_col: "query_text"})
        )

        unique_query_df["query_id"] = unique_query_df.index

        unique_query_df["column_rank"] = 0

        sap_query_map = (
            sap_df[[norm_col]]
            .reset_index()
            .rename(columns={"index": "sap_row_idx"})
            .merge(
                unique_query_df,
                left_on=norm_col,
                right_on="query_text",
                how="left"
            )[["sap_row_idx", "query_id"]]
        )

        log.info(
            f"Unique SAP queries: "
            f"{len(unique_query_df):,}"
        )

        return unique_query_df, sap_query_map

    # -------------------------------------------------
    # Multi-column support
    # -------------------------------------------------

    query_rows = []

    query_text_to_id = {}

    for rank, col in enumerate(match_cols):

        norm_col = f"norm_{col}"

        for _, row in sap_df.iterrows():

            text = row.get(norm_col, "")

            if not text:
                continue

            key = (text, rank)

            if key not in query_text_to_id:

                query_text_to_id[key] = len(query_rows)

                query_rows.append({
                    "query_id": query_text_to_id[key],
                    "query_text": text,
                    "column_rank": rank,
                    "source_column": col
                })

    unique_query_df = pd.DataFrame(query_rows)

    # -------------------------------------------------
    # Build SAP ↔ query map
    # -------------------------------------------------

    map_rows = []

    for sap_idx, row in sap_df.iterrows():

        for rank, col in enumerate(match_cols):

            norm_col = f"norm_{col}"

            text = row.get(norm_col, "")

            if not text:
                continue

            key = (text, rank)

            if key in query_text_to_id:

                map_rows.append({
                    "sap_row_idx": sap_idx,
                    "query_id": query_text_to_id[key]
                })

    sap_query_map = pd.DataFrame(map_rows)

    rank_counts = (
        unique_query_df["column_rank"]
        .value_counts()
        .sort_index()
    )

    rank_labels = []

    for rank, count in rank_counts.items():

        label = (
            "primary"
            if rank == 0
            else f"rank{rank}"
        )

        rank_labels.append(f"{label}={count:,}")

    log.info(
        f"Unique SAP queries: "
        f"{len(unique_query_df):,} "
        f"({', '.join(rank_labels)})"
    )

    return unique_query_df, sap_query_map


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_preprocessing():

    """
    Full preprocessing pipeline.
    """

    sap_df = _load_dataset("sap")

    sbti_df = _load_dataset("sbti")

    # -------------------------------------------------
    # Persist snapshot
    # -------------------------------------------------

    out_path = abs_path(
        cfg("processed.dropped_duplicates")
    )

    ensure_dir(out_path.parent)

    combined = pd.concat(
        [sap_df, sbti_df],
        ignore_index=True
    )

    combined.to_parquet(
        out_path,
        index=False
    )

    log.info(
        f"Saved preprocessed snapshot → {out_path}"
    )

    # -------------------------------------------------
    # Build SAP query tables
    # -------------------------------------------------

    unique_query_df, sap_query_map = (
        build_unique_sap_queries(sap_df)
    )

    return (
        sap_df,
        sbti_df,
        unique_query_df,
        sap_query_map
    )