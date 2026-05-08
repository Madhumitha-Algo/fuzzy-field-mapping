"""
main.py — Primary Pipeline Orchestrator
"""

import argparse
import time

import pandas as pd
from dotenv import load_dotenv

from src.utils import (
    load_config,
    get_logger,
    abs_path,
    ensure_dir,
)

from src.preprocessing import run_preprocessing
from src.variants import run_variant_generation
from src.indexing import run_index_building
from src.retrieval import retrieve_candidates
from src.fuzzy import run_fuzzy_computation
from src.ranking import run_ranking
from src.output import run_output

log = get_logger("main")


# =====================================================
# CHECKPOINT PATHS
# =====================================================

CACHE_DIR = abs_path("data/cache")
ensure_dir(CACHE_DIR)

RETRIEVAL_CHECKPOINT = (
    CACHE_DIR / "retrieval_candidates.parquet"
)

FUZZY_CHECKPOINT = (
    CACHE_DIR / "fuzzy_scored.parquet"
)


# =====================================================
# CLI
# =====================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Entity Matching POC Pipeline"
    )

    parser.add_argument(
        "--config",
        default=None,
        help="Custom config path"
    )

    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuild indices"
    )

    # retrieval toggles
    parser.add_argument(
        "--exact-only",
        action="store_true",
        help="Run only exact matching"
    )

    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Run only BM25 matching"
    )

    parser.add_argument(
        "--semantic-only",
        action="store_true",
        help="Run only semantic matching"
    )

    parser.add_argument(
        "--skip-semantic",
        action="store_true",
        help="Skip semantic matching"
    )

    # debug
    parser.add_argument(
        "--stop-after-retrieval",
        action="store_true",
        help="Stop after retrieval stage"
    )

    # resume support
    parser.add_argument(
        "--resume-from-retrieval",
        action="store_true",
        help="Resume pipeline from saved retrieval checkpoint"
    )

    parser.add_argument(
        "--resume-from-fuzzy",
        action="store_true",
        help="Resume pipeline from saved fuzzy checkpoint"
    )

    parser.add_argument(
        "--skip-bm25-cache",
        action="store_true",
        help="Skip BM25 cache and recompute all BM25 results"
    )

    return parser.parse_args()


# =====================================================
# MAIN PIPELINE
# =====================================================

def run_pipeline(
    config_path=None,
    force_rebuild=False,
    exact_only=False,
    bm25_only=False,
    semantic_only=False,
    skip_semantic=False,
    stop_after_retrieval=False,
    resume_from_retrieval=False,
    resume_from_fuzzy=False,
    skip_bm25_cache=False,
):

    load_dotenv()

    t0 = time.time()

    log.info("=" * 60)
    log.info("Entity Matching Pipeline Started")
    log.info("=" * 60)

    if config_path:
        load_config(config_path)

    # =================================================
    # DETERMINE MODES
    # =================================================

    run_exact = True
    run_bm25 = True
    run_semantic = True

    if exact_only:

        run_bm25 = False
        run_semantic = False

    elif bm25_only:

        run_exact = False
        run_semantic = False

    elif semantic_only:

        run_exact = False
        run_bm25 = False

    if skip_semantic:
        run_semantic = False

    log.info(
        f"Run modes → "
        f"EXACT={run_exact}, "
        f"BM25={run_bm25}, "
        f"SEMANTIC={run_semantic}"
    )

    # =================================================
    # STAGE 1-2
    # =================================================

    log.info("\n[Stage 1-2] Preprocessing")

    (
        sap_df,
        sbti_df,
        unique_query_df,
        sap_query_map_df,
    ) = run_preprocessing()

    # =================================================
    # STAGE 3
    # =================================================

    log.info("\n[Stage 3] Variant Generation")

    variant_df = run_variant_generation(
        sbti_df
    )

    # =================================================
    # STAGE 4-7
    # =================================================

    log.info("\n[Stage 4-7] Index Building")

    exact_index, bm25_data, faiss_data = (
        run_index_building(
            variant_df=variant_df,
            force_rebuild=force_rebuild,
            skip_semantic=not run_semantic,
            skip_bm25=not run_bm25,
        )
    )

    # =================================================
    # STAGE 8-13
    # =================================================

    retrieval_name = []

    if run_exact:
        retrieval_name.append("Exact")

    if run_bm25:
        retrieval_name.append("BM25")

    if run_semantic:
        retrieval_name.append("Semantic")

    # ---------------------------------------------
    # Resume from fuzzy
    # ---------------------------------------------

    if resume_from_fuzzy:

        log.info(
            "\nLoading fuzzy checkpoint..."
        )

        if not FUZZY_CHECKPOINT.exists():

            raise FileNotFoundError(
                f"Fuzzy checkpoint missing: "
                f"{FUZZY_CHECKPOINT}"
            )

        scored_df = pd.read_parquet(
            FUZZY_CHECKPOINT
        )

        log.info(
            f"Loaded fuzzy checkpoint: "
            f"{len(scored_df):,} rows"
        )
        # Fallback for output generation if resuming from fuzzy
        candidates_df = scored_df

    else:

        # -----------------------------------------
        # Retrieval
        # -----------------------------------------

        if resume_from_retrieval:

            log.info(
                "\nLoading retrieval checkpoint..."
            )

            if not RETRIEVAL_CHECKPOINT.exists():

                raise FileNotFoundError(
                    f"Retrieval checkpoint missing: "
                    f"{RETRIEVAL_CHECKPOINT}"
                )

            candidates_df = pd.read_parquet(
                RETRIEVAL_CHECKPOINT
            )

            log.info(
                f"Loaded retrieval checkpoint: "
                f"{len(candidates_df):,} rows"
            )

        else:

            log.info(
                f"\n[Stage 8-13] Retrieval "
                f"({' + '.join(retrieval_name)})"
            )

            retrieval_checkpoint = abs_path(
                "cache/retrieval_candidates.parquet"
            )

            if (
                resume_from_retrieval
                and retrieval_checkpoint.exists()
            ):

                log.info(
                    "Loading retrieval checkpoint..."
                )

                candidates_df = pd.read_parquet(
                    retrieval_checkpoint
                )

            else:

                candidates_df = retrieve_candidates(
                    sap_df=sap_df,
                    sbti_df=sbti_df,
                    unique_query_df=unique_query_df,
                    sap_query_map_df=sap_query_map_df,
                    exact_index=exact_index,
                    bm25_data=bm25_data,
                    faiss_data=faiss_data,
                    run_exact=run_exact,
                    run_bm25=run_bm25,
                    run_semantic=run_semantic,
                    use_bm25_cache=not skip_bm25_cache,
                )

                candidates_df.to_parquet(
                    retrieval_checkpoint,
                    index=False
                )

                log.info(
                    f"Saved retrieval checkpoint → "
                    f"{retrieval_checkpoint}"
                )

        # -----------------------------------------
        # DEBUG MODE EXIT
        # -----------------------------------------

        if stop_after_retrieval:

            log.info(
                "Stopping after retrieval "
                "(debug mode)"
            )

            return

        # =================================================
        # STAGE 14
        # =================================================

        log.info("\n[Stage 14] Fuzzy Features")

        try:

            scored_df = run_fuzzy_computation(
                candidates_df,
                sap_df,
                sbti_df
            )

        except Exception as e:

            log.exception(
                "Fuzzy computation failed"
            )

            raise e

        # =========================================
        # SAVE FUZZY CHECKPOINT
        # =========================================

        scored_df.to_parquet(
            FUZZY_CHECKPOINT,
            index=False
        )

        log.info(
            f"Saved fuzzy checkpoint → "
            f"{FUZZY_CHECKPOINT}"
        )

    # =================================================
    # STAGE 15
    # =================================================

    log.info("\n[Stage 15] Ranking")

    ranked_df = run_ranking(
        scored_df
    )

    # =================================================
    # STAGE 16-18
    # =================================================

    log.info("\n[Stage 16-18] Output")

    final_df, review_df, unmatched_df = run_output(
        ranked_df,
        candidates_df,
        sap_df,
        sbti_df
    )

    elapsed = time.time() - t0

    log.info("\n" + "=" * 60)

    log.info(
        f"Pipeline complete in "
        f"{elapsed:.1f}s"
    )

    log.info(
        f"Final matches : "
        f"{len(final_df):,}"
    )

    log.info(
        f"Review queue  : "
        f"{len(review_df):,}"
    )

    log.info("=" * 60)


# =====================================================
# ENTRYPOINT
# =====================================================

if __name__ == "__main__":

    args = parse_args()

    run_pipeline(
        config_path=args.config,
        force_rebuild=args.rebuild_index,
        exact_only=args.exact_only,
        bm25_only=args.bm25_only,
        semantic_only=args.semantic_only,
        skip_semantic=args.skip_semantic,
        stop_after_retrieval=args.stop_after_retrieval,
        resume_from_retrieval=args.resume_from_retrieval,
        resume_from_fuzzy=args.resume_from_fuzzy,
        skip_bm25_cache=args.skip_bm25_cache,
    )