from __future__ import annotations

import gc
import hashlib
import httpx
import os
import time

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import faiss
from google import genai
from tqdm import tqdm

from src.utils import cfg, abs_path, ensure_dir, get_logger
from src.variants import generate_variants_for_name

log = get_logger(__name__)

# =====================================================
# CACHE — per-file .npy (matches indexing.py)
# =====================================================

_bm25_cache = {}
_query_token_cache = {}
EMBED_CACHE_DIR = abs_path("cache/embeddings")
BM25_RESULTS_CACHE = abs_path("cache/bm25_results.parquet")


def _cache_path(h: str):
    return EMBED_CACHE_DIR / f"{h}.npy"


def _is_cached(h: str) -> bool:
    return _cache_path(h).exists()


def _read_cached(h: str) -> np.ndarray | None:
    path = _cache_path(h)

    try:
        return np.load(str(path))

    except (EOFError, ValueError, OSError) as e:
        log.warning(
            f"Corrupted cache detected: {path} ({e}). "
            f"Hash: {h}. Removing corrupted file and will re-embed."
        )

        try:
            path.unlink()
            log.info(f"Deleted corrupted cache file: {path}")

        except Exception as delete_err:
            log.warning(
                f"Could not delete corrupted file {path}: {delete_err}"
            )

        return None


def _write_cached(h: str, vec: np.ndarray) -> None:
    ensure_dir(EMBED_CACHE_DIR)
    np.save(str(_cache_path(h)), vec)


def _hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# =====================================================
# BM25 RESULTS CACHING
# =====================================================

def _save_bm25_results(records: list[dict], use_cache=True) -> None:
    """Save BM25 results to parquet for reuse."""

    if not use_cache or not records:
        return

    ensure_dir(BM25_RESULTS_CACHE.parent)

    df = pd.DataFrame(records)
    df.to_parquet(str(BM25_RESULTS_CACHE), index=False)

    log.info(f"BM25 results cached → {BM25_RESULTS_CACHE}")


def _load_bm25_results() -> pd.DataFrame | None:
    """Load cached BM25 results if available."""

    if BM25_RESULTS_CACHE.exists():
        df = pd.read_parquet(str(BM25_RESULTS_CACHE))
        log.info(f"Loaded BM25 cache: {len(df):,} records")
        return df

    return None


_client = None


def _init_gemini():
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")

        _client = genai.Client(api_key=api_key)

    return _client


def _embed_text(text):
    """Fallback for single text embedding if needed."""

    client = _init_gemini()

    h = _hash(text)

    if _is_cached(h):
        vec = _read_cached(h)

        if vec is not None:
            return vec

    res = _batch_embed_texts([text])

    return res[0] if res else None


def _get_cached_or_embed(text: str) -> np.ndarray | None:
    """
    Get cached embedding or embed and cache.
    Returns None if embedding fails.
    """

    h = _hash(text)

    # Fast path: file missing
    if not _is_cached(h):
        log.info(
            f"Embedding missing text: "
            f"{text[:60]!r}{'...' if len(text) > 60 else ''}"
        )

        try:
            vecs = _batch_embed_texts([text], timeout=120)

            if not vecs:
                log.warning(
                    f"Failed to embed missing text: {text[:60]!r}"
                )
                return None

            vec = vecs[0]

            _write_cached(h, vec)

            return vec

        except Exception as e:
            log.warning(
                f"Embedding failed for {text[:60]!r}: {e}"
            )
            return None

    # Cached path
    vec = _read_cached(h)

    # Cache corrupted
    if vec is None:
        log.warning(
            f"Re-embedding corrupted cache for: "
            f"{text[:60]!r}"
        )

        try:
            vecs = _batch_embed_texts([text], timeout=120)

            if not vecs:
                return None

            vec = vecs[0]

            _write_cached(h, vec)

            return vec

        except Exception as e:
            log.warning(
                f"Re-embedding failed for {text[:60]!r}: {e}"
            )
            return None

    return vec


def _parse_retry_delay(error: Exception) -> float | None:
    text = str(error)

    if not text:
        return None

    import re

    match = re.search(
        r"retry in ([0-9]+(?:\.[0-9]+)?)s",
        text,
        re.IGNORECASE,
    )

    if match:
        try:
            return float(match.group(1))

        except ValueError:
            return None

    return None


def _batch_embed_texts(
    texts: list[str],
    timeout: int = 120
) -> list[np.ndarray]:
    """
    Embed a list of strings in one API call
    with timeout protection.
    """

    if not texts:
        return []

    client = _init_gemini()

    _RETRYABLE = (
        httpx.ReadTimeout,
        httpx.ConnectTimeout,
        httpx.NetworkError,
        TimeoutError,
    )

    MAX_RETRIES = 8

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            from concurrent.futures import (
                ThreadPoolExecutor,
                TimeoutError as FuturesTimeoutError,
            )

            def embed_task():
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=texts,
                )

                vectors = []

                for emb in response.embeddings:
                    vec = np.array(
                        emb.values,
                        dtype=np.float32
                    )

                    vec = vec / (
                        np.linalg.norm(vec) + 1e-8
                    )

                    vectors.append(vec)

                return vectors

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(embed_task)

                vectors = future.result(timeout=timeout)

            gc.collect()

            return vectors

        except Exception as e:
            message = str(e)

            if (
                "RESOURCE_EXHAUSTED" in message
                or "429" in message
            ):
                retry_delay = _parse_retry_delay(e)

                if retry_delay is None:
                    retry_delay = min(60, 2 ** attempt)

                else:
                    retry_delay = max(retry_delay, 1.0)

                if attempt == MAX_RETRIES:
                    log.error(
                        f"Quota exhausted and retry limit reached: {e}"
                    )
                    raise

                log.warning(
                    f"Quota exhausted on embedding request. "
                    f"Waiting {retry_delay:.1f}s before retry "
                    f"({attempt}/{MAX_RETRIES})."
                )

                time.sleep(retry_delay)

                continue

            if isinstance(e, _RETRYABLE):
                wait = min(60, 2 ** attempt)

                if attempt == MAX_RETRIES:
                    log.error(
                        f"Batch embedding failed after "
                        f"{MAX_RETRIES} retries: {e}"
                    )
                    raise

                log.warning(
                    f"Network/timeout error, retrying in "
                    f"{wait}s... ({attempt}/{MAX_RETRIES})"
                )

                time.sleep(wait)

                continue

            log.error(f"Embedding failed: {e}")
            raise

    return []


# =====================================================
# EXACT
# =====================================================

def exact_lookup(query, exact_index):
    return exact_index.get(query, [])


def priority_exact_search(
    sap_row,
    exact_index
):
    cols = cfg(
        "sap.match_columns",
        []
    )[:2]

    for col in cols:
        norm_col = f"norm_{col}"

        val = sap_row.get(
            norm_col,
            ""
        )

        if not val:
            continue

        for vtype, variant in generate_variants_for_name(val):

            # IMPORTANT:
            # exact search ONLY on canonical/reduced

            if vtype not in {"canonical", "reduced"}:
                continue

            hits = exact_lookup(
                variant,
                exact_index
            )

            if hits:
                return hits, col

    return [], None


# =====================================================
# BM25
# =====================================================

def _tokenize(text: str) -> list[str]:
    """
    Character n-gram tokenizer for robust name matching.
    """

    if not text:
        return []

    n = cfg("retrieval.bm25_ngram", 2)

    try:
        n = int(n)

    except (TypeError, ValueError):
        n = 2

    n = max(2, n)

    t = f"  {text.lower()}  "

    return [
        t[i:i+n]
        for i in range(len(t) - (n - 1))
    ]


def _merge_candidate_record(
    existing: dict,
    new: dict
) -> dict:

    existing["bm25_score"] = max(
        float(existing.get("bm25_score", 0.0)),
        float(new.get("bm25_score", 0.0))
    )

    existing["semantic_score"] = max(
        float(existing.get("semantic_score", 0.0)),
        float(new.get("semantic_score", 0.0))
    )

    existing["best_column_rank"] = min(
        int(existing.get("best_column_rank", 99)),
        int(new.get("best_column_rank", 99))
    )

    existing["matched_column"] = (
        existing.get("matched_column")
        or new.get("matched_column")
    )

    existing["is_exact"] = (
        bool(existing.get("is_exact", False))
        or bool(new.get("is_exact", False))
    )

    if existing["is_exact"]:
        existing["match_type"] = "EXACT"

    elif (
        existing["bm25_score"] > 0
        and existing["semantic_score"] > 0
    ):
        existing["match_type"] = "BM25_SEMANTIC"

    elif existing["bm25_score"] > 0:
        existing["match_type"] = "BM25_ONLY"

    elif existing["semantic_score"] > 0:
        existing["match_type"] = "SEMANTIC_ONLY"

    return existing


def bm25_search(
    query,
    bm25,
    bm25_rows,
    top_k
):
    if not query:
        return []

    cache_key = (query, top_k)

    if cache_key in _bm25_cache:
        return _bm25_cache[cache_key]

    global _query_token_cache

    if query in _query_token_cache:
        tokens = _query_token_cache[query]

    else:
        tokens = _tokenize(query)
        _query_token_cache[query] = tokens

    if not tokens:
        return []

    scores = bm25.get_scores(tokens)

    top = np.argpartition(scores, -top_k)[-top_k:]
    top = top[np.argsort(scores[top])[::-1]]

    min_score = cfg("retrieval.bm25_min_score", 0.0)
    try:
        min_score = float(min_score)
    except (TypeError, ValueError):
        min_score = 0.0

    results = [
        (bm25_rows[i], float(scores[i]))
        for i in top
        if scores[i] >= min_score
    ]

    _bm25_cache[cache_key] = results

    return results


def _build_bm25_records(
    query_variant_map,
    query_to_sap_rows,
    bm25,
    bm25_rows,
    top_k,
):
    bm25_record_map: dict[tuple[int, int], dict] = {}

    total_queries = len(query_variant_map)
    total_variants = sum(len(v) for v in query_variant_map.values())
    log.info(
        f"Computing BM25 candidates for {total_queries:,} queries "
        f"({total_variants:,} variants) with top_k={top_k}"
    )

    start_time = time.time()

    # Flatten all variants into a single list with their metadata for tqdm progress tracking
    all_variant_items = []
    for query_id, qvars in query_variant_map.items():
        sap_rows = query_to_sap_rows.get(query_id, [])
        if sap_rows:
            for qv in qvars:
                all_variant_items.append((query_id, sap_rows, qv))

    log.info(f"Starting BM25 variant search across {len(all_variant_items):,} variants...")

    # Process with tqdm progress bar
    for query_id, sap_rows, qv in tqdm(
        all_variant_items,
        desc="BM25 variants",
        total=len(all_variant_items),
        unit="variant"
    ):
        query_text = qv["query_text"]
        rank = int(qv.get("column_rank", 99))

        hits = bm25_search(
            query_text,
            bm25,
            bm25_rows,
            top_k,
        )

        for sbti_idx, score in hits:
            for sap_idx in sap_rows:
                key = (sap_idx, sbti_idx)
                record = bm25_record_map.setdefault(
                    key,
                    {
                        "sap_row_idx": sap_idx,
                        "sbti_row_idx": sbti_idx,
                        "is_exact": False,
                        "matched_column": None,
                        "bm25_score": 0.0,
                        "semantic_score": 0.0,
                        "best_column_rank": rank,
                        "match_type": "BM25_ONLY",
                    },
                )

                record["bm25_score"] = max(
                    float(record["bm25_score"]),
                    score,
                )
                record["best_column_rank"] = min(
                    int(record["best_column_rank"]),
                    rank,
                )

    total_time = (time.time() - start_time) / 60.0
    log.info(
        f"BM25 candidate computation complete: "
        f"{len(bm25_record_map):,} unique records generated in {total_time:.2f} mins"
    )

    return list(bm25_record_map.values())


# =====================================================
# SEMANTIC
# =====================================================

def semantic_search(
    query,
    faiss_index,
    faiss_rows,
    top_k
):
    vec = _embed_text(query)

    if vec is None:
        return []

    vec = vec.reshape(1, -1)

    scores, pos = faiss_index.search(
        vec,
        top_k
    )

    return [
        (faiss_rows[p], float(s))
        for p, s in zip(pos[0], scores[0])
        if p >= 0
    ]


# =====================================================
# MAIN
# =====================================================

def retrieve_candidates(
    sap_df,
    sbti_df,
    unique_query_df,
    sap_query_map_df,
    exact_index,
    bm25_data=None,
    faiss_data=None,
    run_exact=True,
    run_bm25=True,
    run_semantic=True,
    use_bm25_cache=True,
):

    bm25, bm25_rows = (
        bm25_data if bm25_data else (None, None)
    )

    faiss_index, faiss_rows = (
        faiss_data if faiss_data else (None, None)
    )

    record_map: dict[tuple[int, int], dict] = {}

    exact_done = set()

    total = len(sap_df)
    query_total = len(unique_query_df)

    log.info(f"Unique query count: {query_total:,}")
    log.info(f"Retrieval started for {total:,} SAP rows")

    query_to_sap_rows = (
        sap_query_map_df
        .groupby("query_id")["sap_row_idx"]
        .apply(list)
        .to_dict()
    )

    # =================================================
    # EXACT
    # =================================================

    if run_exact:
        log.info("[STEP 1] EXACT MATCHING STARTED")

        for idx, (sap_idx, row) in enumerate(
            sap_df.iterrows()
        ):
            hits, col = priority_exact_search(
                row,
                exact_index
            )

            if hits:
                record = {
                    "sap_row_idx": sap_idx,
                    "sbti_row_idx": hits[0],
                    "is_exact": True,
                    "matched_column": col,
                    "bm25_score": 1.0,
                    "semantic_score": 1.0,
                    "best_column_rank": 0,
                    "match_type": "EXACT"
                }

                record_map[(sap_idx, hits[0])] = record
                exact_done.add(sap_idx)

            if idx % 10000 == 0 and idx > 0:
                log.info(
                    f"Exact processed: {idx:,}/{total:,}"
                )

        log.info(
            f"Exact matches found: {len(exact_done):,}"
        )

    exact_query_ids = set()

    for _, row in sap_query_map_df.iterrows():

        if row["sap_row_idx"] in exact_done:
            exact_query_ids.add(row["query_id"])

    remaining_query_df = unique_query_df[
        ~unique_query_df["query_id"].isin(exact_query_ids)
    ]

    log.info(
        f"Remaining unique queries after exact: "
        f"{len(remaining_query_df):,}"
    )

    # =================================================
    # PRECOMPUTE QUERY VARIANTS
    # =================================================

    log.info("Precomputing UNIQUE query variants...")

    query_variant_map = {}

    for _, row in remaining_query_df.iterrows():

        query_id = row["query_id"]
        query_text = row["query_text"]

        column_rank = int(
            row.get("column_rank", 0)
        )

        variants = []

        for vtype, variant in generate_variants_for_name(
            query_text
        ):
            if vtype not in {"canonical", "reduced"}:
                continue

            variants.append({
                "query_text": variant,
                "column_rank": column_rank
            })

        dedup = {}

        for v in variants:
            dedup[v["query_text"]] = v

        query_variant_map[query_id] = list(
            dedup.values()
        )

    total_query_variants = sum(
        len(v)
        for v in query_variant_map.values()
    )

    log.info(
        f"Query variants precomputed: "
        f"{len(query_variant_map):,} query groups, "
        f"{total_query_variants:,} unique variants"
    )

    # =================================================
    # BM25
    # =================================================

    bm25_records = []

    if run_bm25 and bm25:

        top_k = int(cfg("retrieval.bm25_top_k", 10))

        if use_bm25_cache:
            cached_bm25 = _load_bm25_results()

            if cached_bm25 is not None:
                bm25_records = cached_bm25.to_dict(
                    'records'
                )

                for rec in bm25_records:
                    record_map[
                        (
                            rec["sap_row_idx"],
                            rec["sbti_row_idx"]
                        )
                    ] = rec

                log.info(
                    f"Using cached BM25 results: "
                    f"{len(bm25_records):,} records"
                )
            else:
                log.info(
                    "BM25 cache not found; computing BM25 candidates..."
                )
                bm25_records = _build_bm25_records(
                    query_variant_map,
                    query_to_sap_rows,
                    bm25,
                    bm25_rows,
                    top_k,
                )

                if bm25_records:
                    _save_bm25_results(
                        bm25_records,
                        use_cache=True,
                    )

        else:
            log.info(
                "Computing BM25 candidates without cache..."
            )
            bm25_records = _build_bm25_records(
                query_variant_map,
                query_to_sap_rows,
                bm25,
                bm25_rows,
                top_k,
            )

        for rec in bm25_records:
            key = (
                rec["sap_row_idx"],
                rec["sbti_row_idx"]
            )

            if key in record_map:
                _merge_candidate_record(
                    record_map[key],
                    rec,
                )
            else:
                record_map[key] = rec

        log.info(
            f"BM25 candidates generated: "
            f"{len(bm25_records):,} records"
        )

    elif run_bm25:
        log.warning(
            "BM25 enabled but BM25 index is unavailable. "
            "No BM25 candidates were generated."
        )

    # =================================================
    # SEMANTIC
    # =================================================

    if run_semantic and faiss_index:

        log.info(
            "[STEP 3] SEMANTIC MATCHING STARTED "
            "(Primary + Secondary)"
        )

        all_unique_variants = set()

        for qv_list in query_variant_map.values():
            for qv in qv_list:
                all_unique_variants.add(
                    qv["query_text"]
                )

        all_unique_variants_list = list(
            all_unique_variants
        )

        log.info(
            f"Semantic search will process "
            f"{len(all_unique_variants_list):,} "
            f"unique variants"
        )

        # =============================================
        # FAST CACHE CHECK (FIXED)
        # =============================================

        log.info(
            "Scanning embedding cache "
            "(FAST existence-only check)..."
        )

        start_cache_scan = time.time()

        missing_variants = []
        total_checked = 0

        for v in all_unique_variants_list:

            h = _hash(v)

            # IMPORTANT FIX:
            # ONLY check file existence
            # DO NOT np.load() 326k files

            if not _is_cached(h):
                missing_variants.append(v)

            total_checked += 1

            if total_checked % 50000 == 0:
                elapsed = (
                    time.time() - start_cache_scan
                ) / 60

                log.info(
                    f"Cache scan progress: "
                    f"{total_checked:,}/"
                    f"{len(all_unique_variants_list):,} "
                    f"({elapsed:.2f} mins)"
                )

        cache_scan_time = (
            time.time() - start_cache_scan
        ) / 60

        log.info(
            f"Cache check complete: "
            f"{len(missing_variants):,} "
            f"variants need embedding"
        )

        log.info(
            f"Cache scan took "
            f"{cache_scan_time:.2f} mins"
        )

        # =============================================
        # EMBED MISSING VARIANTS
        # =============================================

        if missing_variants:

            log.info(
                f"Embedding "
                f"{len(missing_variants):,} "
                f"new query variants..."
            )

            batch_size = 100

            batches = [
                missing_variants[i: i + batch_size]
                for i in range(
                    0,
                    len(missing_variants),
                    batch_size
                )
            ]

            log.info(
                f"Embedding in "
                f"{len(batches):,} batches "
                f"of up to {batch_size}"
            )

            from concurrent.futures import (
                ThreadPoolExecutor
            )

            def process_batch(batch):

                try:
                    vecs = _batch_embed_texts(
                        batch,
                        timeout=120
                    )

                    cached_count = 0

                    for txt, vec in zip(batch, vecs):

                        if vec is not None:
                            _write_cached(
                                _hash(txt),
                                vec
                            )

                            cached_count += 1

                    log.info(
                        f"Cached "
                        f"{cached_count}/"
                        f"{len(batch)} embeddings"
                    )

                except Exception as e:
                    log.error(
                        f"Batch embedding failed "
                        f"for {len(batch)} texts: {e}"
                    )

            # IMPORTANT FIX:
            # Reduced thread count

            with ThreadPoolExecutor(
                max_workers=3
            ) as executor:

                list(
                    tqdm(
                        executor.map(
                            process_batch,
                            batches
                        ),
                        total=len(batches),
                        desc="Embedding retrieval queries"
                    )
                )

            log.info("Batch embedding complete.")

        else:
            log.info(
                "All query variants already cached."
            )

        # =============================================
        # FAISS SEARCH
        # =============================================

        top_k = cfg(
            "retrieval.semantic_top_k",
            10
        )

        log.info(
            f"Running batch FAISS search for "
            f"{len(all_unique_variants_list):,} "
            f"variants with top_k={top_k}"
        )

        variant_to_hits = {}

        search_batch_size = 10000

        failed_embeddings = 0
        skipped_variants = []

        batch_count = (
            len(all_unique_variants_list)
            + search_batch_size - 1
        ) // search_batch_size

        semantic_search_start = time.time()

        for i in tqdm(
            range(
                0,
                len(all_unique_variants_list),
                search_batch_size
            ),
            desc="Batch FAISS search"
        ):

            batch_txt = all_unique_variants_list[
                i: i + search_batch_size
            ]

            batch_num = (
                i // search_batch_size
            ) + 1

            log.info(
                f"FAISS batch "
                f"{batch_num}/{batch_count}: "
                f"loading {len(batch_txt):,} embeddings"
            )

            batch_start = time.time()

            batch_results = [
                _get_cached_or_embed(txt)
                for txt in batch_txt
            ]

            log.info(
                f"Embedding load completed in "
                f"{(time.time()-batch_start)/60:.2f} mins"
            )

            successful_pairs = [
                (txt, vec)
                for txt, vec in zip(
                    batch_txt,
                    batch_results
                )
                if vec is not None
            ]

            failed_variants = [
                txt
                for txt, vec in zip(
                    batch_txt,
                    batch_results
                )
                if vec is None
            ]

            if failed_variants:

                failed_embeddings += len(
                    failed_variants
                )

                skipped_variants.extend(
                    failed_variants
                )

                log.warning(
                    f"Skipping "
                    f"{len(failed_variants)} "
                    f"failed embeddings"
                )

                for txt in failed_variants:
                    variant_to_hits[txt] = []

            if successful_pairs:

                successful_txt, successful_vecs = zip(
                    *successful_pairs
                )

                matrix = np.stack(
                    successful_vecs
                ).astype(np.float32)

                faiss_start = time.time()

                scores, pos = faiss_index.search(
                    matrix,
                    top_k
                )

                faiss_elapsed = time.time() - faiss_start
                elapsed = time.time() - semantic_search_start
                completed = batch_num
                remaining = batch_count - completed
                eta = (
                    elapsed / completed * remaining
                    if completed > 0 else 0.0
                )

                log.info(
                    f"FAISS search completed in "
                    f"{faiss_elapsed:.2f}s | "
                    f"semantic ETA: {eta/60:.2f} mins"
                )

                for local_idx, txt in enumerate(
                    successful_txt
                ):
                    hits = []

                    for p, s in zip(
                        pos[local_idx],
                        scores[local_idx]
                    ):
                        if p >= 0:
                            hits.append(
                                (
                                    faiss_rows[p],
                                    float(s)
                                )
                            )

                    variant_to_hits[txt] = hits

                del matrix
                gc.collect()

        if failed_embeddings > 0:
            log.error(
                f"Total failed embeddings: "
                f"{failed_embeddings:,}"
            )

        log.info(
            f"Batch FAISS search complete. "
            f"Retrieved hits for "
            f"{len(variant_to_hits):,} variants"
        )

        # =============================================
        # BUILD SEMANTIC CANDIDATES
        # =============================================

        sap_with_semantic_primary = set()

        for idx, (_, row) in enumerate(
            remaining_query_df.iterrows()
        ):

            query_id = row["query_id"]

            column_rank = int(
                row.get("column_rank", 0)
            )

            qvars = query_variant_map[query_id]

            semantic_candidates = {}

            for qv in qvars:

                q = qv["query_text"]
                rank = qv["column_rank"]

                for sbti_idx, score in variant_to_hits.get(q, []):

                    c = semantic_candidates.setdefault(
                        sbti_idx,
                        {
                            "score": 0.0,
                            "rank": rank
                        }
                    )

                    c["score"] = max(
                        c["score"],
                        score
                    )

                    c["rank"] = min(
                        c["rank"],
                        rank
                    )

            if not semantic_candidates:
                continue

            sap_rows = query_to_sap_rows.get(
                query_id,
                []
            )

            if column_rank == 0:

                for sap_idx in sap_rows:
                    sap_with_semantic_primary.add(
                        sap_idx
                    )

            else:
                sap_rows = [
                    s
                    for s in sap_rows
                    if s not in sap_with_semantic_primary
                ]

            for sap_idx in sap_rows:

                for sbti_idx, v in semantic_candidates.items():

                    record = {
                        "sap_row_idx": sap_idx,
                        "sbti_row_idx": sbti_idx,
                        "is_exact": False,
                        "matched_column": None,
                        "bm25_score": 0.0,
                        "semantic_score": v["score"],
                        "best_column_rank": v["rank"],
                        "match_type": "SEMANTIC_ONLY"
                    }

                    key = (
                        sap_idx,
                        sbti_idx
                    )

                    if key in record_map:
                        _merge_candidate_record(
                            record_map[key],
                            record
                        )

                    else:
                        record_map[key] = record

            if idx % 5000 == 0 and idx > 0:
                log.info(
                    f"Semantic lookup: "
                    f"{idx:,}/"
                    f"{len(remaining_query_df):,}"
                )

        log.info(
            "[STEP 3] SEMANTIC MATCHING FINISHED"
        )

    out = pd.DataFrame(record_map.values())

    log.info(
        f"Total candidate rows: {len(out):,}"
    )

    return out