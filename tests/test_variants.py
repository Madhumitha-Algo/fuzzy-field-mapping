"""
test_variants.py

Run ONLY:
1. preprocessing
2. variant generation

Used to inspect the generated searchable variants table
without running the full pipeline.
"""

import pandas as pd

from src.preprocessing import run_preprocessing
from src.variants import run_variant_generation


# ─────────────────────────────────────────────────────────────
# RUN PREPROCESSING
# ─────────────────────────────────────────────────────────────

print("\nRunning preprocessing...\n")

sap_df, sbti_df = run_preprocessing()


# ─────────────────────────────────────────────────────────────
# RUN VARIANT GENERATION
# ─────────────────────────────────────────────────────────────

print("\nGenerating variants table...\n")

variant_df = run_variant_generation(sbti_df)


# ─────────────────────────────────────────────────────────────
# DISPLAY SAMPLE
# ─────────────────────────────────────────────────────────────

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)

print("\nVARIANT TABLE SAMPLE:\n")

print(
    variant_df[
        [
            "sbti_id",
            "variant_text",
            "variant_type",
            "source_column",
            "variant_rank"
        ]
    ].head(100)
)


# ─────────────────────────────────────────────────────────────
# SAVE DEBUG CSV
# ─────────────────────────────────────────────────────────────

preview_path = "output/variant_preview.csv"

variant_df.to_csv(
    preview_path,
    index=False
)

print(f"\nSaved variant preview → {preview_path}\n")


# ─────────────────────────────────────────────────────────────
# OPTIONAL QUICK CHECKS
# ─────────────────────────────────────────────────────────────

print("Variant counts by type:\n")

print(
    variant_df["variant_type"]
    .value_counts()
)

print("\nDone.\n")