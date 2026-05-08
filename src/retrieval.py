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
            log.warning(f"Could not delete corrupted file {path}: {delete_err}")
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
    """Get cached embedding or embed and cache. Returns None if embedding fails."""
    h = _hash(text)
    vec = _read_cached(h)
    if vec is not None:
        return vec

    # Cache miss or corrupted — re-embed
    log.info(f"Re-embedding text (cache miss/corrupted): {text[:60]!r}{'...' if len(text) > 60 else ''}")
    try:
        vecs = _batch_embed_texts([text], timeout=120)
        if not vecs:
            log.warning(f"Failed to re-embed: {text[:60]!r}")
            return None
        vec = vecs[0]
        _write_cached(h, vec)
        log.info(f"Successfully cached re-embedded text: {h}")
        return vec
    except Exception as e:
        log.warning(f"Re-embedding failed for {text[:60]!r}: {e}")
        return None


def _parse_retry_delay(error: Exception) -> float | None:
    text = str(error)
    if not text:
        return None

    # Look for retry delay in seconds, e.g. "Please retry in 46.720101617s."
    import re
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", text, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _batch_embed_texts(texts: list[str], timeout: int = 120) -> list[np.ndarray]:
    """Embed a list of strings in one API call with timeout protection."""
    if not texts:
        return []
    
    client = _init_gemini()
    
    _RETRYABLE = (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.NetworkError, TimeoutError)
    MAX_RETRIES = 8

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            import signal
            
            def timeout_handler(signum, frame):
                raise TimeoutError(f"Embedding request timed out after {timeout}s")
            
            old_handler = None
            if hasattr(signal, 'SIGALRM'):
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(timeout)
            
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=texts,
                )

                vectors = []
                for emb in response.embeddings:
                    vec = np.array(emb.values, dtype=np.float32)
                    vec = vec / (np.linalg.norm(vec) + 1e-8)
                    vectors.append(vec)

                del response
                gc.collect()
                return vectors
            finally:
                if hasattr(signal, 'SIGALRM'):
                    signal.alarm(0)
                    if old_handler is not None:
                        signal.signal(signal.SIGALRM, old_handler)

        except Exception as e:
            message = str(e)
            if "RESOURCE_EXHAUSTED" in message or "429" in message:
                retry_delay = _parse_retry_delay(e)
                if retry_delay is None:
                    retry_delay = min(60, 2 ** attempt)
                else:
                    retry_delay = max(retry_delay, 1.0)
                if attempt == MAX_RETRIES:
                    log.error(f"Quota exhausted and retry limit reached: {e}")
                    raise
                log.warning(
                    f"Quota exhausted on embedding request. Waiting {retry_delay:.1f}s "
                    f"before retry ({attempt}/{MAX_RETRIES})."
                )
                time.sleep(retry_delay)
                continue

            if isinstance(e, _RETRYABLE):
                wait = min(60, 2 ** attempt)
                if attempt == MAX_RETRIES:
                    log.error(f"Batch embedding failed after {MAX_RETRIES} retries: {e}")
                    raise
                log.warning(f"Network/timeout error, retrying in {wait}s... ({attempt}/{MAX_RETRIES})")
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
    )

    for col in cols:
        norm_col = f"norm_{col}"
        val = sap_row.get(
            norm_col,
            ""
        )
        if not val:
            continue

        for vtype, variant in generate_variants_for_name(val):
            # IMPORTANT: exact search ONLY on canonical/reduced
            if vtype not in {"canonical", "reduced"}:
                continue

            hits = exact_lookup(variant, exact_index)
            if hits:
                return hits, col

    return [], None


# =====================================================
# BM25
# =====================================================

def _tokenize(text: str) -> list[str]:
    """Character n-gram tokenizer for robust name matching."""
    if not text:
        return []
    n = cfg("retrieval.bm25_ngram", 3)
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 3
    n = max(3, n)
    t = f"  {text.lower()}  "
    return [t[i:i+n] for i in range(len(t) - (n - 1))]


def _merge_candidate_record(existing: dict, new: dict) -> dict:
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
    existing["matched_column"] = existing.get("matched_column") or new.get("matched_column")
    existing["is_exact"] = bool(existing.get("is_exact", False)) or bool(new.get("is_exact", False))

    if existing["is_exact"]:
        existing["match_type"] = "EXACT"
    elif existing["bm25_score"] > 0 and existing["semantic_score"] > 0:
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

    # MUCH faster than full argsort
    top = np.argpartition(scores, -top_k)[-top_k:]
    top = top[np.argsort(scores[top])[::-1]]

    results = [
        (bm25_rows[i], float(scores[i]))
        for i in top
        if scores[i] > 0
    ]
    _bm25_cache[cache_key] = results
    return results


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
    scores, pos = faiss_index.search(vec, top_k)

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
        for idx, (sap_idx, row) in enumerate(sap_df.iterrows()):
            hits, col = priority_exact_search(row, exact_index)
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
                log.info(f"Exact processed: {idx:,}/{total:,}")
        log.info(f"Exact matches found: {len(exact_done):,}")

    exact_query_ids = set()
    for _, row in sap_query_map_df.iterrows():
        if row["sap_row_idx"] in exact_done:
            exact_query_ids.add(row["query_id"])

    remaining_query_df = unique_query_df[
        ~unique_query_df["query_id"].isin(exact_query_ids)
    ]

    log.info(f"Remaining unique queries after exact: {len(remaining_query_df):,}")

    # =================================================
    # PRECOMPUTE QUERY VARIANTS
    # =================================================
    log.info("Precomputing UNIQUE query variants...")
    query_variant_map = {}
    for _, row in remaining_query_df.iterrows():
        query_id = row["query_id"]
        query_text = row["query_text"]
        column_rank = int(row.get("column_rank", 0))
        variants = []
        for vtype, variant in generate_variants_for_name(query_text):
            if vtype not in {"canonical", "reduced"}:
                continue
            variants.append({"query_text": variant, "column_rank": column_rank})

        dedup = {}
        for v in variants:
            dedup[v["query_text"]] = v
        query_variant_map[query_id] = list(dedup.values())

    # =================================================
    # BM25 (with caching)
    # =================================================
    bm25_records = []
    
    if run_bm25 and bm25:
        # Try to load from cache first
        if use_bm25_cache:
            cached_bm25 = _load_bm25_results()
            if cached_bm25 is not None:
                bm25_records = cached_bm25.to_dict('records')
                for rec in bm25_records:
                    record_map[(rec["sap_row_idx"], rec["sbti_row_idx"])] = rec
                log.info(f"Using cached BM25 results: {len(bm25_records):,} records")
            else:
                log.info("[STEP 2] BM25 MATCHING STARTED (Primary + Secondary)")
                top_k = cfg("retrieval.bm25_top_k", 10)
                final_k = cfg("retrieval.final_candidates", 20)

                sap_with_primary_match = set()

                for idx, (_, row) in enumerate(remaining_query_df.iterrows()):
                    query_id = row["query_id"]
                    column_rank = int(row.get("column_rank", 0))
                    qvars = query_variant_map[query_id]
                    candidates = {}

                    for qv in qvars:
                        q = qv["query_text"]
                        rank = qv["column_rank"]
                        for sbti_idx, score in bm25_search(q, bm25, bm25_rows, top_k):
                            c = candidates.setdefault(sbti_idx, {"score": 0.0, "rank": rank})
                            c["score"] = max(c["score"], score)
                            c["rank"] = min(c["rank"], rank)

                    if not candidates:
                        continue

                    mx = max(v["score"] for v in candidates.values()) or 1.0
                    top_candidates = sorted(
                        candidates.items(),
                        key=lambda x: x[1]["score"],
                        reverse=True
                    )[:final_k]

                    sap_rows = query_to_sap_rows.get(query_id, [])
                    
                    if column_rank == 0:
                        for sap_idx in sap_rows:
                            sap_with_primary_match.add(sap_idx)
                    else:
                        sap_rows = [s for s in sap_rows if s not in sap_with_primary_match]

                    for sap_idx in sap_rows:
                        for sbti_idx, v in top_candidates:
                            record = {
                                "sap_row_idx": sap_idx,
                                "sbti_row_idx": sbti_idx,
                                "is_exact": False,
                                "matched_column": None,
                                "bm25_score": (v["score"] / mx),
                                "semantic_score": 0.0,
                                "best_column_rank": v["rank"],
                                "match_type": "BM25_ONLY"
                            }
                            bm25_records.append(record)
                            key = (sap_idx, sbti_idx)
                            if key in record_map:
                                _merge_candidate_record(record_map[key], record)
                            else:
                                record_map[key] = record

                    if idx % 5000 == 0 and idx > 0:
                        log.info(f"BM25 processed: {idx:,}/{len(remaining_query_df):,}")
                
                _save_bm25_results(bm25_records, use_cache=use_bm25_cache)
        else:
            log.info("[STEP 2] BM25 MATCHING STARTED (Primary + Secondary, cache disabled)")
            top_k = cfg("retrieval.bm25_top_k", 10)
            final_k = cfg("retrieval.final_candidates", 20)

            sap_with_primary_match = set()

            for idx, (_, row) in enumerate(remaining_query_df.iterrows()):
                query_id = row["query_id"]
                column_rank = int(row.get("column_rank", 0))
                qvars = query_variant_map[query_id]
                candidates = {}

                for qv in qvars:
                    q = qv["query_text"]
                    rank = qv["column_rank"]
                    for sbti_idx, score in bm25_search(q, bm25, bm25_rows, top_k):
                        c = candidates.setdefault(sbti_idx, {"score": 0.0, "rank": rank})
                        c["score"] = max(c["score"], score)
                        c["rank"] = min(c["rank"], rank)

                if not candidates:
                    continue

                mx = max(v["score"] for v in candidates.values()) or 1.0
                top_candidates = sorted(
                    candidates.items(),
                    key=lambda x: x[1]["score"],
                    reverse=True
                )[:final_k]

                sap_rows = query_to_sap_rows.get(query_id, [])
                
                if column_rank == 0:
                    for sap_idx in sap_rows:
                        sap_with_primary_match.add(sap_idx)
                else:
                    sap_rows = [s for s in sap_rows if s not in sap_with_primary_match]

                for sap_idx in sap_rows:
                    for sbti_idx, v in top_candidates:
                        record = {
                            "sap_row_idx": sap_idx,
                            "sbti_row_idx": sbti_idx,
                            "is_exact": False,
                            "matched_column": None,
                            "bm25_score": (v["score"] / mx),
                            "semantic_score": 0.0,
                            "best_column_rank": v["rank"],
                            "match_type": "BM25_ONLY"
                        }
                        bm25_records.append(record)
                        key = (sap_idx, sbti_idx)
                        if key in record_map:
                            _merge_candidate_record(record_map[key], record)
                        else:
                            record_map[key] = record

                if idx % 5000 == 0 and idx > 0:
                    log.info(f"BM25 processed: {idx:,}/{len(remaining_query_df):,}")

    # =================================================
    # SEMANTIC
    # =================================================
    if run_semantic and faiss_index:
        log.info("[STEP 3] SEMANTIC MATCHING STARTED (Primary + Secondary)")

        all_unique_variants = set()
        for qv_list in query_variant_map.values():
            for qv in qv_list:
                all_unique_variants.add(qv["query_text"])
        
        all_unique_variants_list = list(all_unique_variants)
        missing_variants = []
        for v in all_unique_variants_list:
            h = _hash(v)
            if not _is_cached(h) or _read_cached(h) is None:
                missing_variants.append(v)
        
        if missing_variants:
            log.info(f"Embedding {len(missing_variants):,} new query variants (Parallel)...")
            batch_size = 100
            batches = [missing_variants[i : i + batch_size] for i in range(0, len(missing_variants), batch_size)]
            
            from concurrent.futures import ThreadPoolExecutor
            def process_batch(b):
                try:
                    log.debug(f"Re-embedding batch of {len(b)} missing/corrupted variants...")
                    vecs = _batch_embed_texts(b, timeout=120)
                    cached_count = 0
                    for txt, vec in zip(b, vecs):
                        if vec is not None:
                            _write_cached(_hash(txt), vec)
                            cached_count += 1
                    log.info(f"Successfully cached {cached_count}/{len(b)} re-embedded variants")
                except Exception as e:
                    log.error(f"Batch re-embedding failed for {len(b)} texts: {e}")

            with ThreadPoolExecutor(max_workers=10) as executor:
                list(tqdm(executor.map(process_batch, batches), total=len(batches), desc="Embedding retrieval queries"))
            log.info("Re-embedding complete.")
            log.info("Batch embedding complete.")
        else:
            log.info("All query variants already cached.")

        top_k = cfg("retrieval.semantic_top_k", 10)

        log.info(f"Running batch FAISS search for {len(all_unique_variants_list):,} variants...")
        variant_to_hits = {}
        search_batch_size = 10000
        failed_embeddings = 0
        skipped_variants = []
        
        for i in tqdm(range(0, len(all_unique_variants_list), search_batch_size), desc="Batch FAISS search"):
            batch_txt = all_unique_variants_list[i : i + search_batch_size]
            batch_results = [_get_cached_or_embed(txt) for txt in batch_txt]
            
            # Separate successful embeddings from failed ones
            successful_pairs = [(txt, vec) for txt, vec in zip(batch_txt, batch_results) if vec is not None]
            failed_variants = [txt for txt, vec in zip(batch_txt, batch_results) if vec is None]
            
            # Log failed embeddings
            if failed_variants:
                failed_embeddings += len(failed_variants)
                skipped_variants.extend(failed_variants)
                log.warning(
                    f"Skipping {len(failed_variants)} failed embeddings in batch {i//search_batch_size + 1}: "
                    f"{failed_variants[:3]}{'...' if len(failed_variants) > 3 else ''}"
                )
                # Mark failed variants as having no hits
                for txt in failed_variants:
                    variant_to_hits[txt] = []
            
            # Run FAISS search only on successful embeddings
            if successful_pairs:
                successful_txt, successful_vecs = zip(*successful_pairs)
                matrix = np.stack(successful_vecs).astype(np.float32)
                scores, pos = faiss_index.search(matrix, top_k)
                
                for local_idx, txt in enumerate(successful_txt):
                    hits = []
                    for p, s in zip(pos[local_idx], scores[local_idx]):
                        if p >= 0:
                            hits.append((faiss_rows[p], float(s)))
                    variant_to_hits[txt] = hits
                
                del matrix
                gc.collect()
        
        if failed_embeddings > 0:
            log.error(
                f"Total failed embeddings: {failed_embeddings:,} out of {len(all_unique_variants_list):,}. "
                f"These variants will not contribute to semantic search results."
            )

        log.info("Batch FAISS search complete.")

        # Track which SAP rows got semantic matches from primary column
        sap_with_semantic_primary = set()

        for idx, (_, row) in enumerate(remaining_query_df.iterrows()):
            query_id = row["query_id"]
            column_rank = int(row.get("column_rank", 0))
            qvars = query_variant_map[query_id]
            semantic_candidates = {}

            for qv in qvars:
                q = qv["query_text"]
                rank = qv["column_rank"]
                for sbti_idx, score in variant_to_hits.get(q, []):
                    c = semantic_candidates.setdefault(sbti_idx, {"score": 0.0, "rank": rank})
                    c["score"] = max(c["score"], score)
                    c["rank"] = min(c["rank"], rank)

            if not semantic_candidates:
                continue

            sap_rows = query_to_sap_rows.get(query_id, [])
            
            # Only record if primary column or if SAP row has no primary semantic match yet
            if column_rank == 0:
                for sap_idx in sap_rows:
                    sap_with_semantic_primary.add(sap_idx)
            else:
                # Secondary column - only if SAP row doesn't already have primary semantic match
                sap_rows = [s for s in sap_rows if s not in sap_with_semantic_primary]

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
                    key = (sap_idx, sbti_idx)
                    if key in record_map:
                        _merge_candidate_record(record_map[key], record)
                    else:
                        record_map[key] = record

            if idx % 5000 == 0 and idx > 0:
                log.info(f"Semantic lookup: {idx:,}/{len(remaining_query_df):,}")

        log.info("[STEP 3] SEMANTIC MATCHING FINISHED")

    out = pd.DataFrame(record_map.values())
    log.info(f"Total candidate rows: {len(out):,}")
    return out