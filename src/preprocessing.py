"""
preprocessing.py — Stage 1 & 2: Load raw CSV datasets, normalise name columns.
 
Priority-aware loading
───────────────────────
Both SAP and SBTI configs list `match_columns` in priority order (index 0 = highest).
This module:
  1. Loads the raw files.
  2. Normalises every match column in place (lowercase, strip punctuation,
     strip legal suffixes).
  3. Deduplicates within each dataset on the *primary* match column (C1).
  4. Persists `dropped_duplicates.parquet` containing deduplicated datasets.
  5. Persists `actual_duplicates_removed.parquet` containing the duplicate rows that were removed.
 
The priority ordering is preserved in the column list — retrieval.py uses
it to try C1 first, then C2, then C3, etc.
"""
 
import re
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
_PUNCT_RE = re.compile(r"[^\w\s]")   # keeps alphanumerics + whitespace
_WHITESPACE_RE = re.compile(r"\s+")
 
 
def _suffix_pattern() -> re.Pattern:
    global _SUFFIX_RE
    if _SUFFIX_RE is None:
        _SUFFIX_RE = _build_suffix_pattern()
    return _SUFFIX_RE
 
 
SAP_PREFIX_NOISE = re.compile(
    r"""^(
        \(CASH\)\s*         |   # (CASH) prefix
        CASH\s+             |   # CASH standalone prefix
        CMPS\s*[-–]\s*      |   # CMPS - prefix
        ARMK\s+             |   # ARMK prefix
        APPEL\s+            |   # APPEL prefix
        ID\s*\(CASH\)\s*    |   # ID(CASH) prefix
        [#*\+]+\s*          |   # Leading # * + characters
        \*+[A-Z]{0,3}\s+    |   # ****AM style prefix
        \(\w+\)\s*              # Any (WORD) prefix
    )""",
    re.IGNORECASE | re.VERBOSE,
)
 
 
def _suffix_pattern() -> re.Pattern:
    global _SUFFIX_RE
    if _SUFFIX_RE is None:
        _SUFFIX_RE = _build_suffix_pattern()
    return _SUFFIX_RE
 
 
def normalise_name(raw: str | None, source: str = "") -> str:
    """
    Apply the full normalisation pipeline to a single string:
      1. Lowercase
      2. Remove SAP-specific prefix noise (if source is 'sap')
      3. Strip legal suffixes (from config)
      4. Remove punctuation
      5. Collapse whitespace
      6. Strip leading/trailing spaces
    Returns an empty string for None / NaN inputs.
    """
    if not isinstance(raw, str) or not raw.strip():
        return ""
    text = raw.lower()
    # Remove SAP-specific prefix noise if source is SAP
    if source.lower() == "sap":
        text = SAP_PREFIX_NOISE.sub("", text)
    text = _suffix_pattern().sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text
 
 
def normalise_column(series: pd.Series, source: str = "") -> pd.Series:
    """Vectorised normalise over a whole column."""
    return series.fillna("").apply(lambda x: normalise_name(x, source))
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Dataset loader
# ──────────────────────────────────────────────────────────────────────────────
 
def _load_dataset(dataset_key: str) -> pd.DataFrame:
    """
    Load one dataset (sap or sbti) from config.
    Reads only the id column + match_columns + extra_columns.
    Normalises every match column in-place.
    Adds a `_source` tag column.
    """
    file_path = abs_path(cfg(f"{dataset_key}.file_path"))
    id_col = cfg(f"{dataset_key}.id_column")
    match_cols = cfg(f"{dataset_key}.match_columns", [])
    extra_cols = cfg(f"{dataset_key}.extra_columns", [])
 
    if not match_cols:
        raise ValueError(f"No match_columns configured for '{dataset_key}'.")
 
    all_cols = [id_col] + match_cols + extra_cols
    # Some columns may not exist — keep only those that do after loading header
    log.info(f"Loading {dataset_key.upper()} from {file_path}")
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
 
    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"[{dataset_key}] Columns not found in file: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Keep all columns from the original CSV instead of dropping unconfigured ones
    df = df.copy()
 
    # Normalise each match column; store as `norm_{original_col}`
    for col in match_cols:
        df[f"norm_{col}"] = normalise_column(df[col], dataset_key)
 
    df["_source"] = dataset_key
    log.info(f"  Loaded {len(df):,} rows, {len(match_cols)} match column(s).")
    return df
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Deduplication
# ──────────────────────────────────────────────────────────────────────────────
 
def _deduplicate(df: pd.DataFrame, primary_norm_col: str, dataset_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop duplicates on the primary (highest-priority) normalised match column.
    Keeps first occurrence.
   
    Returns (deduped_df, dropped_duplicates_df)
    """
    before = len(df)
    # Get mask for first occurrences (to keep)
    mask_keep = ~df.duplicated(subset=[primary_norm_col], keep="first")
    df_deduped = df[mask_keep].reset_index(drop=True)
    # Get the dropped rows (duplicates)
    df_dropped = df[~mask_keep].reset_index(drop=True)
    after = len(df_deduped)
    log.info(f"  [{dataset_key}] Dedup on '{primary_norm_col}': {before:,} → {after:,} rows (dropped {before-after:,})")
    return df_deduped, df_dropped

def build_unique_sap_queries(
    sap_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Build unique SAP query table with multi-column fallback.

    Generates queries from:
      1. Primary column (ShipTo Desc) - column_rank=0
      2. Secondary column (SoldTo Desc) - column_rank=1

    Returns
    -------
    unique_query_df
        One row per unique (query_text, column_rank) pair
        with query_id, query_text, and column_rank

    sap_query_map
        Maps original sap_row_idx -> query_id (many-to-many)
    """

    match_cols = cfg(
        "sap.match_columns",
        []
    )

    if len(match_cols) < 2:
        log.warning(f"Less than 2 match columns configured. Using primary only.")
        # Fallback to original single-column logic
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
            f"Unique SAP queries (primary only): "
            f"{len(unique_query_df):,} from {len(sap_df):,} SAP rows"
        )
        return unique_query_df, sap_query_map

    # Multi-column: support all configured SAP match columns.
    query_rows = []
    query_text_to_id = {}  # (query_text, column_rank) -> query_id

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

    # Build mapping: each SAP row can map to multiple queries.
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

    rank_counts = unique_query_df["column_rank"].value_counts().sort_index()
    rank_labels = []
    for rank, count in rank_counts.items():
        label = "primary" if rank == 0 else f"rank{rank}"
        rank_labels.append(f"{label}={count:,}")

    log.info(
        f"Unique SAP queries (multi-column): "
        f"{len(unique_query_df):,} queries "
        f"({', '.join(rank_labels)}) "
        f"from {len(sap_df):,} SAP rows"
    )

    return unique_query_df, sap_query_map
 
 
# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────
 
def run_preprocessing() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full Stage 1 & 2:
      - Load SAP and SBTI datasets
      - Normalise match columns
      - Persist preprocessed data snapshot to data/processed/dropped_duplicates.parquet
      - Return (sap_df, sbti_df)
    """
    sap_df = _load_dataset("sap")
    sbti_df = _load_dataset("sbti")
 
    # Persist preprocessed data snapshot (no rows removed)
    out_path = abs_path(cfg("processed.dropped_duplicates"))
    ensure_dir(out_path.parent)
    combined = pd.concat([sap_df, sbti_df], ignore_index=True)
    combined.to_parquet(out_path, index=False)
    log.info(f"Saved preprocessed data snapshot → {out_path}  ({len(combined):,} total rows)")


    # -------------------------------------------------
    # Build unique SAP query table
    # -------------------------------------------------

    unique_query_df, sap_query_map = (
        build_unique_sap_queries(
            sap_df
        )
    )

    return (
        sap_df,
        sbti_df,
        unique_query_df,
        sap_query_map
    )
 