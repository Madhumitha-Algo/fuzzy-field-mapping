from __future__ import annotations

import pandas as pd
from typing import Optional

from src.utils import cfg, abs_path, ensure_dir, get_logger

log = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Variant generators
# ──────────────────────────────────────────────────────────────────────────────

def _acronym(
    tokens: list[str],
    ignore_tokens: set[str]
) -> Optional[str]:

    # remove tiny junk tokens
    tokens = [
        t for t in tokens
        if len(t) > 1
    ]

    filtered = [
        t for t in tokens
        if t not in ignore_tokens
    ]

    # require at least 4 meaningful tokens
    if len(filtered) < 4:
        return None

    acronym = "".join(
        t[0] for t in filtered
    )

    # acronym must be at least 3 chars
    if len(acronym) < 3:
        return None

    blocked = set(
        cfg("variant_generation.blocked_acronyms", [])
    )

    if acronym.lower() in blocked:
        return None

    return acronym.lower()


def _reduced_form(
    tokens: list[str],
    generic_terms: set[str]
) -> Optional[str]:

    # remove tiny junk tokens
    tokens = [
        t for t in tokens
        if len(t) > 1
    ]

    reduced = [
        t for t in tokens
        if t not in generic_terms
    ]

    removed_count = len(tokens) - len(reduced)

    if removed_count < 1:
        return None

    if len(reduced) == 0:
        return None

    if len(reduced) == 1 and len(reduced[0]) < 5:
        return None

    result = " ".join(reduced).strip()

    if len(result) < 5:
        return None

    return result.lower()


def _hybrid_form(
    tokens: list[str],
    generic_terms: set[str]
) -> Optional[str]:

    tokens = [
        t for t in tokens
        if len(t) > 1
    ]

    meaningful_tokens = [
        t for t in tokens
        if t not in generic_terms
    ]

    if len(meaningful_tokens) < 3:
        return None

    acronym = "".join(
        t[0]
        for t in meaningful_tokens[:-1]
    )

    last_word = meaningful_tokens[-1]

    if len(acronym) < 3:
        return None

    blocked_last_words = {
        "media",
        "trading",
        "services",
        "solutions",
        "systems",
        "technologies",
        "holdings",
        "partners",
        "partnership",
        "logistics",
        "industries",
        "foods",
        "group"
    }

    if last_word in blocked_last_words:
        return None

    hybrid = f"{acronym} {last_word}"

    if len(hybrid) < 6:
        return None

    return hybrid.lower()


def generate_variants_for_name(norm_name: str) -> list[tuple[str, str]]:

    if not norm_name:
        return []

    generic_terms = set(
        cfg("variant_generation.generic_terms", [])
    )

    tokens = norm_name.split()

    # reject ultra-short names
    if len(norm_name) < 4:
        return []

    # reject single-token short junk
    if len(tokens) == 1 and len(tokens[0]) < 6:
        return []

    candidates = []

    # canonical
    candidates.append(
        ("canonical", norm_name)
    )

    # acronym DISABLED
    # acronym = _acronym(tokens, generic_terms)
    # if acronym:
    #     candidates.append(("acronym", acronym))

    # reduced
    reduced = _reduced_form(
        tokens,
        generic_terms
    )

    if reduced and reduced != norm_name:
        candidates.append(
            ("reduced", reduced)
        )

    # hybrid
    hybrid = _hybrid_form(
        tokens,
        generic_terms
    )

    if hybrid:
        candidates.append(
            ("hybrid", hybrid)
        )

    # deduplicate
    seen = set()
    out = []

    for vtype, variant in candidates:

        if not variant:
            continue

        if variant in seen:
            continue

        seen.add(variant)

        out.append((vtype, variant))

    return out


# ──────────────────────────────────────────────────────────────────────────────
# Build variant table for SBTI (reference corpus)
# ──────────────────────────────────────────────────────────────────────────────

def build_sbti_variant_table(sbti_df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand SBTI rows into searchable variants.
    """

    id_col = cfg("sbti.id_column")
    match_cols = cfg("sbti.match_columns", [])

    records = []

    for row_idx, row in sbti_df.iterrows():

        for rank, col in enumerate(match_cols):

            norm_col = f"norm_{col}"

            norm_name = row.get(norm_col, "")

            if not norm_name:
                continue

            for vtype, variant in generate_variants_for_name(norm_name):

                # KEEP ONLY canonical + reduced
                if vtype not in {"canonical", "reduced"}:
                    continue

                records.append(
                    {
                        "sbti_row_idx": row_idx,
                        "sbti_id": row[id_col],
                        "variant_text": variant,
                        "source_column": col,
                        "variant_rank": rank,
                        "variant_type": vtype,
                        "variant_weight": {
                            "canonical": 1.0,
                            "reduced": 0.9,
                        }[vtype],
                    }
                )

    variant_df = pd.DataFrame(records)

    variant_df = variant_df.drop_duplicates(
        subset=["sbti_row_idx", "variant_text"],
        keep="first"
    )

    variant_df = variant_df.reset_index(drop=True)

    log.info(
        "\nVariant type counts:\n%s",
        variant_df["variant_type"].value_counts()
    )

    log.info(
        f"Total searchable variants: {len(variant_df):,}"
    )

    return variant_df


# ──────────────────────────────────────────────────────────────────────────────
# Build query variants for SAP row
# ──────────────────────────────────────────────────────────────────────────────

def query_variants_for_row(sap_row: pd.Series) -> list[dict]:

    match_cols = cfg("sap.match_columns", [])

    queries = []
    seen = set()

    for rank, col in enumerate(match_cols):

        norm_col = f"norm_{col}"

        norm_name = sap_row.get(norm_col, "")

        if not norm_name:
            continue

        for vtype, variant in generate_variants_for_name(norm_name):

            # IMPORTANT:
            # reduce BM25 explosion
            if vtype not in {"canonical", "reduced"}:
                continue

            if variant in seen:
                continue

            seen.add(variant)

            queries.append(
                {
                    "query_text": variant,
                    "source_column": col,
                    "column_rank": rank,
                    "variant_type": vtype,
                }
            )

    return queries


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_variant_generation(sbti_df: pd.DataFrame) -> pd.DataFrame:

    variant_df = build_sbti_variant_table(sbti_df)

    out_path = abs_path(
        cfg("processed.searchable_variants")
    )

    ensure_dir(out_path.parent)

    variant_df.to_parquet(
        out_path,
        index=False
    )

    log.info(
        f"Saved searchable_variants.parquet → {out_path}"
    )

    return variant_df