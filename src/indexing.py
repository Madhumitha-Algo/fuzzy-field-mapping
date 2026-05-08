"""
indexing.py — Stages 4–7: Build and persist search indices.
 
Three indices are built over the SBTI variant table:
 
  1. exact_index   (dict)  — normalised string → list[sbti_row_idx]
  2. bm25_index    (BM25Okapi) — token-based sparse retrieval
  3. faiss_index   (faiss.IndexFlatIP) — dense semantic retrieval via
                              Gemini embeddings (embedding-001 model)
 
All indices are cached to disk so they survive across pipeline runs.
Re-build is forced when the variant table changes (or manually triggered).
"""
 
from __future__ import annotations
 
import gc
import os
import pickle
import re
import time
from pathlib import Path
 
import faiss
import httpx
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import google.genai as genai
from google.genai.errors import ClientError
from tqdm import tqdm
 
from src.utils import cfg, abs_path, ensure_dir, get_logger
 
log = get_logger(__name__)
 
 
# ──────────────────────────────────────────────────────────────────────────────
# 1. Exact index
# ──────────────────────────────────────────────────────────────────────────────
 
def build_exact_index(variant_df: pd.DataFrame) -> dict[str, list[int]]:
    """
    Returns {variant_text: [sbti_row_idx, ...]}
    One text can map to multiple SBTI rows (genuine duplicates or same name).
    """
    index: dict[str, list[int]] = {}
    for _, row in variant_df.iterrows():
        text = row["variant_text"]
        idx = int(row["sbti_row_idx"])
        index.setdefault(text, []).append(idx)
    log.info(f"Exact index: {len(index):,} unique keys.")
    
    sample_keys = list(index.keys())[:10]

    log.info("\nExact index sample:")
    for k in sample_keys:
        log.info(f"KEY: '{k}' -> {index[k][:3]}")
    return index
 
 
def save_exact_index(index: dict, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "wb") as fh:
        pickle.dump(index, fh)
    log.info(f"Saved exact_index → {path}")
 
 
def load_exact_index(path: Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)
 
 
# ──────────────────────────────────────────────────────────────────────────────
# 2. BM25 index
# ──────────────────────────────────────────────────────────────────────────────
 
def build_bm25_index(variant_df: pd.DataFrame) -> tuple[BM25Okapi, list[int]]:
    """
    Returns (bm25, corpus_row_indices) where corpus_row_indices[i]
    maps position i in the BM25 corpus back to sbti_row_idx.
    """

    texts = variant_df["variant_text"].tolist()
    row_indices = variant_df["sbti_row_idx"].tolist()
    tokenised = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenised)
    log.info(f"BM25 index: {len(texts):,} unique documents.")
    return bm25, row_indices
 
 
def save_bm25_index(bm25: BM25Okapi, row_indices: list[int], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "wb") as fh:
        pickle.dump({"bm25": bm25, "row_indices": row_indices}, fh)
    log.info(f"Saved bm25_index → {path}")
 
 
def load_bm25_index(path: Path) -> tuple[BM25Okapi, list[int]]:
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    return obj["bm25"], obj["row_indices"]
 
 
# ──────────────────────────────────────────────────────────────────────────────
# 3. FAISS + embedding index
# ──────────────────────────────────────────────────────────────────────────────

import hashlib
from google import genai


# ---------------------------------------------------------------------------
# Per-file embedding cache: cache/embeddings/<md5_hash>.npy
# Avoids loading a single giant JSON (700+ MB) into memory all at once.
# ---------------------------------------------------------------------------
EMBED_CACHE_DIR = abs_path("cache/embeddings")


def _get_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set")
    return api_key


def _init_gemini():
    api_key = _get_gemini_api_key()
    return genai.Client(api_key=api_key)


def _hash_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _cache_path_for(h: str) -> Path:
    return EMBED_CACHE_DIR / f"{h}.npy"


def _is_cached(h: str) -> bool:
    return _cache_path_for(h).exists()


def _tokenize(text: str) -> list[str]:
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


def _read_cached(h: str) -> np.ndarray | None:
    path = _cache_path_for(h)
    try:
        return np.load(str(path))
    except (EOFError, ValueError, OSError) as e:
        log.warning(
            f"Invalid cached embedding file {path}: {e}. "
            "Removing corrupted cache file."
        )
        try:
            path.unlink()
        except Exception:
            pass
        return None


def _write_cached(h: str, vec: np.ndarray) -> None:
    ensure_dir(EMBED_CACHE_DIR)
    np.save(str(_cache_path_for(h)), vec)


def _parse_retry_delay(error: Exception) -> float | None:
    text = str(error)
    if not text:
        return None

    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", text, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _is_resource_exhausted(error: Exception) -> bool:
    text = str(error)
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def build_faiss_index(
    variant_df: pd.DataFrame,
) -> tuple[
    faiss.IndexFlatIP,
    None,
    list[int]
]:
    client = _init_gemini()

    # Small batch size: each response JSON must fit in RAM.
    # 5 texts x 3072 floats x ~8 bytes ≈ 120 KB per batch — safe.
    # Batches of 100 return ~25 MB JSON which exhausts memory in httpx.
    batch_size = min(int(cfg("embedding.batch_size", 5)), 5)

    texts = variant_df["variant_text"].tolist()
    row_indices = variant_df["sbti_row_idx"].tolist()

    log.info(f"Preparing embeddings for {len(texts):,} texts (batch_size={batch_size})...")

    # =================================================
    # SEPARATE CACHED vs MISSING TEXTS
    # Per-file cache: one tiny .npy per text hash.
    # We never load all embeddings at once.
    # =================================================
    cached_hashes: list[tuple[int, str]] = []
    missing_texts: list[str] = []
    missing_positions: list[int] = []

    for i, text in enumerate(texts):
        h = _hash_text(text)
        if _is_cached(h):
            vec = _read_cached(h)
            if vec is not None:
                cached_hashes.append((i, h))
            else:
                missing_texts.append(text)
                missing_positions.append(i)
        else:
            missing_texts.append(text)
            missing_positions.append(i)

    log.info(f"Cached  : {len(cached_hashes):,}")
    log.info(f"Missing : {len(missing_texts):,}")

    # =================================================
    # LAZY-INIT FAISS
    # =================================================
    faiss_index: faiss.IndexFlatIP | None = None

    def _init_faiss(dim: int) -> faiss.IndexFlatIP:
        log.info(f"Initialising FAISS index (dim={dim})")
        return faiss.IndexFlatIP(dim)

    # =================================================
    # EMBED MISSING TEXTS → STREAM INTO FAISS
    # =================================================
    _RETRYABLE = (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.NetworkError)
    MAX_RETRIES = 8

    if missing_texts:
        for start in tqdm(
            range(0, len(missing_texts), batch_size),
            desc="Embedding batches",
        ):
            batch = missing_texts[start : start + batch_size]

            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    response = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=batch,
                    )

                    batch_vectors = np.array(
                        [x.values for x in response.embeddings],
                        dtype=np.float32,
                    )

                    del response  # free large response immediately

                    norms = np.linalg.norm(batch_vectors, axis=1, keepdims=True)
                    batch_vectors /= norms + 1e-8

                    if faiss_index is None:
                        faiss_index = _init_faiss(batch_vectors.shape[1])

                    faiss_index.add(batch_vectors)

                    # Persist each vector as its own tiny .npy file
                    for local_i, vec in enumerate(batch_vectors):
                        h = _hash_text(missing_texts[start + local_i])
                        _write_cached(h, vec)

                    del batch_vectors
                    gc.collect()

                    pending_idx = start // batch_size
                    if (pending_idx + 1) % 20 == 0:
                        log.info(f"Progress: batch {pending_idx + 1} done")

                    break  # success — exit retry loop

                except ClientError as e:
                    if _is_resource_exhausted(e):
                        retry_delay = _parse_retry_delay(e) or min(60, 2 ** attempt)
                        if attempt == MAX_RETRIES:
                            log.error(
                                f"Batch {start // batch_size} failed after "
                                f"{MAX_RETRIES} retries: {e}"
                            )
                            raise
                        log.warning(
                            f"Quota exhausted on batch {start // batch_size}. "
                            f"Retrying in {retry_delay:.1f}s "
                            f"({attempt}/{MAX_RETRIES})..."
                        )
                        time.sleep(retry_delay)
                        continue
                    log.error(
                        f"Embedding batch {start // batch_size} failed: {e}"
                    )
                    raise

                except _RETRYABLE as e:
                    wait = min(60, 2 ** attempt)
                    if attempt == MAX_RETRIES:
                        log.error(
                            f"Batch {start // batch_size} failed after "
                            f"{MAX_RETRIES} retries: {e}"
                        )
                        raise
                    log.warning(
                        f"Network timeout on batch {start // batch_size} "
                        f"(attempt {attempt}/{MAX_RETRIES}), "
                        f"retrying in {wait}s..."
                    )
                    time.sleep(wait)

                except Exception as e:
                    log.error(
                        f"Embedding batch {start // batch_size} failed: {e}"
                    )
                    raise

        log.info("All new embeddings computed and cached.")

    # =================================================
    # ADD CACHED VECTORS → FAISS (chunk by chunk)
    # =================================================
    if cached_hashes:
        if faiss_index is None:
            sample_vec = _read_cached(cached_hashes[0][1])
            faiss_index = _init_faiss(sample_vec.shape[0])
            del sample_vec

        for chunk_start in tqdm(
            range(0, len(cached_hashes), batch_size),
            desc="Loading cached embeddings",
        ):
            chunk_entries = cached_hashes[chunk_start : chunk_start + batch_size]
            chunk = np.stack(
                [_read_cached(h) for _, h in chunk_entries]
            ).astype(np.float32)
            faiss_index.add(chunk)
            del chunk
            gc.collect()

    log.info(f"FAISS index built: {faiss_index.ntotal:,} vectors")
    return (faiss_index, None, row_indices)


def save_faiss_index(
    faiss_index: faiss.IndexFlatIP,
    embeddings: np.ndarray,
    row_indices: list[int],
    index_path: Path,
    embeddings_path: Path,
) -> None:

    ensure_dir(index_path.parent)

    faiss.write_index(
        faiss_index,
        str(index_path)
    )

    log.info(
        f"Saved FAISS index → "
        f"{index_path}"
    )

    emb_df = pd.DataFrame({
        "sbti_row_idx": row_indices,
        "embedding_pos": list(
            range(len(row_indices))
        )
    })

    ensure_dir(
        embeddings_path.parent
    )

    emb_df.to_parquet(
        embeddings_path,
        index=False
    )

    log.info(
        f"Saved embedding map → "
        f"{embeddings_path}"
    )


def load_faiss_index(
    index_path: Path,
    embeddings_path: Path
) -> tuple[
    faiss.IndexFlatIP,
    list[int]
]:

    faiss_index = faiss.read_index(
        str(index_path)
    )

    emb_df = pd.read_parquet(
        embeddings_path
    )

    row_indices = (
        emb_df["sbti_row_idx"]
        .tolist()
    )

    return (
        faiss_index,
        row_indices
    )

 
 
# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────
 
def run_index_building(
    variant_df: pd.DataFrame,
    force_rebuild: bool = False,
    skip_semantic: bool = False,
    skip_bm25: bool = False,
) -> tuple[dict, tuple[BM25Okapi, list[int]] | None, tuple[faiss.IndexFlatIP, list[int]] | None]:
    """
    Stages 4–7: Build (or load from cache) all three indices.
   
    Args:
        variant_df: DataFrame with variants
        force_rebuild: Force rebuild of all indices
        skip_semantic: If True, skip FAISS/semantic index building (useful for testing exact+BM25)
        skip_bm25: If True, skip BM25 index building (run exact matching only)
 
    Returns
    ───────
    exact_index    : dict
    bm25_data      : (BM25Okapi, row_indices) or None if skip_bm25=True
    faiss_data     : (faiss.IndexFlatIP, row_indices) or None if skip_semantic=True
    """
    exact_path = abs_path(cfg("cache.exact_index"))
    bm25_path = abs_path(cfg("cache.bm25_index"))
    faiss_path = abs_path(cfg("cache.faiss_index"))
    emb_path = abs_path(cfg("cache.variant_embeddings"))

# =====================================================
# EXACT INDEX
# =====================================================

    if exact_path.exists() and not force_rebuild:

        log.info("Loading cached exact index...")
        exact_index = load_exact_index(exact_path)

    else:

        log.info("Building exact index...")
        exact_index = build_exact_index(variant_df)
        save_exact_index(exact_index, exact_path)

    # =====================================================
    # BM25 INDEX
    # =====================================================

    if skip_bm25:

        log.info("Skipping BM25 index (skip_bm25=True)")
        bm25_data = None

    elif bm25_path.exists() and not force_rebuild:

        log.info("Loading cached BM25 index...")
        bm25_data = load_bm25_index(bm25_path)

    else:

        log.info("Building BM25 index...")
        bm25, bm25_row_indices = build_bm25_index(variant_df)
        save_bm25_index(
            bm25,
            bm25_row_indices,
            bm25_path
        )
        bm25_data = (
            bm25,
            bm25_row_indices
        )

    # =====================================================
    # FAISS INDEX
    # =====================================================

    if skip_semantic:

        log.info(
            "Skipping FAISS/semantic index "
            "(skip_semantic=True)"
        )
        faiss_data = None

    elif (
        faiss_path.exists()
        and emb_path.exists()
        and not force_rebuild
    ):

        log.info("Loading cached FAISS index...")
        faiss_data = load_faiss_index(
            faiss_path,
            emb_path
        )

    else:

        log.info("Building FAISS index...")

        faiss_index, embeddings, faiss_row_indices = (
            build_faiss_index(variant_df)
        )

        save_faiss_index(
            faiss_index,
            embeddings,
            faiss_row_indices,
            faiss_path,
            emb_path
        )

        faiss_data = (
            faiss_index,
            faiss_row_indices
        )

    return (
        exact_index,
        bm25_data,
        faiss_data
    )