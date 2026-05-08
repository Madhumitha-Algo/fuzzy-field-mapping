# Entity Matching POC

A modular, config-driven pipeline for fuzzy entity matching between SAP and SBTI datasets.

---

## Architecture

```
RAW DATA → NORMALISATION → VARIANT GENERATION → INDEX BUILDING
→ EXACT RETRIEVAL → BM25 + EMBEDDING RETRIEVAL → CANDIDATE UNION
→ FUZZY FEATURE COMPUTATION → WEIGHTED RANKING → FINAL OUTPUT
```

---

## Quick Start

### Prerequisites

Ensure you have [Poetry](https://python-poetry.org/) installed. If not, install it:

```bash
pip install poetry
```

### Installation & Setup

```bash
# Install dependencies using Poetry
poetry install

# Activate the Poetry environment
poetry shell

# Optional: set environment variables
cp .env .env.local          # optional: set LOG_LEVEL etc.

# Run the pipeline
poetry run python main.py

# Force-rebuild indices (optional)
poetry run python main.py --rebuild-index
```

### Running without activating the shell

You can also run commands directly with Poetry without activating the shell:

```bash
poetry run python main.py
poetry run python main.py --rebuild-index
```

---

## Configuration (`config/config.json`)

Every dataset detail and tuning parameter lives in `config.json`.

### Dataset Columns

```json
"sap": {
  "file_path": "data/input/sap/sap_data.csv",
  "id_column": "SAP_ID",
  "match_columns": ["Company_Name", "Vendor_Name", "Short_Name"],
  "extra_columns": []
}
```

- **`match_columns`** is an ordered priority list: C1 (index 0) → C2 → C3 …
- The pipeline tries C1 first for exact lookup; if no hit, all columns feed BM25/semantic search.
- **`extra_columns`** are carried through to the output but not used for matching.

```json
"sbti": {
  "file_path": "data/input/sbti/sbti_data.csv",
  "id_column": "SBTI_ID",
  "match_columns": ["Company_Name", "Alias"],
  "extra_columns": []
}
```

### Thresholds

| Parameter       | Default | Meaning                                     |
|-----------------|---------|---------------------------------------------|
| `auto_accept`   | 0.92    | Score above this → automatic match          |
| `review_lower`  | 0.75    | Score between bounds → human review queue   |

### Scoring Weights

```
Final Score = 0.35 × Semantic + 0.30 × BM25 + 0.35 × Fuzzy
```

All three weights must sum to 1.0. Adjustable in config.

### Embedding Model

Change `embedding.model` to any `sentence-transformers` compatible model.  
Default: `all-MiniLM-L6-v2` (fast, small, good quality).

---

## Folder Structure

```
entity_matching_poc/
├── main.py                   # pipeline orchestrator
├── pyproject.toml            # Poetry dependencies and project metadata
├── poetry.lock               # locked dependency versions
├── .env
├── config/
│   └── config.json           # all tunable parameters
├── data/
│   ├── input/
│   │   ├── sap/              # drop SAP CSV here
│   │   └── sbti/             # drop SBTI CSV here
│   ├── processed/            # intermediate parquets
│   └── cache/                # BM25 / FAISS / exact indices
├── output/
│   ├── final_joined_dataset.csv
│   └── review_queue.csv
└── src/
    ├── preprocessing.py      # Stage 1-2
    ├── variants.py           # Stage 3
    ├── indexing.py           # Stage 4-7
    ├── retrieval.py          # Stage 8-13
    ├── fuzzy.py              # Stage 14
    ├── ranking.py            # Stage 15
    ├── output.py             # Stage 16-18
    └── utils.py              # shared helpers
```

---

## Priority-Column Logic (detailed)

For each SAP row, the pipeline:

1. **Exact search** — iterates SAP columns C1 → C2 → C3, tries all name variants.  
   First hit short-circuits to score = 1.0; no further search needed.

2. **Fuzzy search** — if no exact match, all SAP column variants feed BM25 + FAISS.  
   Candidates are collected from all columns; a small rank-bonus rewards C1 hits.

3. **Fuzzy features** — for each candidate pair, all (SAP col × SBTI col) combinations
   are scored; the best pairwise fuzzy score is kept.

4. **Final score** — `0.35×Semantic + 0.30×BM25 + 0.35×Fuzzy + tiny rank bonus`.

---

## Outputs

| File                         | Contents                                          |
|------------------------------|---------------------------------------------------|
| `final_joined_dataset.csv`   | Auto-accepted matches (score > 0.92)              |
| `review_queue.csv`           | Borderline matches (0.75 < score ≤ 0.92)          |
| `data/processed/*.parquet`   | Intermediate data (deduped rows, exact matches)   |
| `data/cache/`                | Persisted indices (reused on subsequent runs)     |

---

## Re-running & Caching

Indices are cached automatically. On a second run the pipeline loads them from
`data/cache/` — skipping the slow embedding step.

To force a fresh build:
```bash
python main.py --rebuild-index
```

Or delete `data/cache/` manually.
